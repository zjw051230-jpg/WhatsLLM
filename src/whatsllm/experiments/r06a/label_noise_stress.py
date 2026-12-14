"""Isolated low-confidence label-noise stress test for R06A.

All simulated corruption is applied to a copy of admitted P1+P2 external labels.
The clean R06 Dev-50 labels and nested validation rows are never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from ...split import PROJECT_ROOT
from .m7c0_atlas_ngram import (
    ARM_TEMPERATURES,
    RUNS_ROOT,
    SCORING_ARMS,
    SUBMISSION_SCOPE,
    TRAINING_SCOPE,
    UNIT_CONFIGS,
    _balanced_sample_weights,
    _class_balanced_metrics,
    _probability_metrics,
    load_r06a_inputs,
    run_unit,
)


STRESS_ROOT = RUNS_ROOT / "STRESS_label_noise"
STRESS_ARTIFACTS = PROJECT_ROOT / "research/NTL-R06A/artifacts"
SEEDS = (601, 602, 603)
FLIP_RATES = (0.0, 0.10, 0.20)
FLAG_RATE = 0.40
FLAGGED_WEIGHTS = (1.0, 0.5)
SINGLETONS = ("kimi-k3", "qwen3.8-max")
MECHANISMS = ("uniform", "sibling")
STRESS_ARMS = ("C0", "C1n")


def _stable_hash(*parts: str) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode("utf-8")).hexdigest()


def _family_siblings(label: str) -> tuple[str, ...]:
    family = LABEL_TO_FAMILY[label]
    return tuple(candidate for candidate in CANONICAL_LABELS if LABEL_TO_FAMILY[candidate] == family and candidate != label)


def noise_design(external: pd.DataFrame, seed: int) -> dict[str, Any]:
    """Build nested 40%-flag, 10%, and 20% selections within model x P1/P2 strata."""
    frame = external.reset_index(drop=True).copy()
    if "source" not in frame.columns:
        raise ValueError("external table must retain its P1/P2 source stratum")
    eligible = ~frame.model.astype(str).isin(SINGLETONS).to_numpy()
    flagged = np.zeros(len(frame), dtype=bool)
    selected: dict[float, set[int]] = {rate: set() for rate in FLIP_RATES}
    strata: dict[str, Any] = {}
    for label in CANONICAL_LABELS:
        for source in ("P1", "P2"):
            indices = np.flatnonzero(eligible & (frame.model.astype(str).to_numpy() == label) & (frame.source.astype(str).to_numpy() == source))
            if not len(indices):
                continue
            ordered = sorted(indices.tolist(), key=lambda index: (_stable_hash(seed, label, source, frame.id.iloc[index]), str(frame.id.iloc[index])))
            flag_count = int(math.ceil(FLAG_RATE * len(ordered)))
            flagged[ordered[:flag_count]] = True
            for rate in (0.10, 0.20):
                flip_count = int(math.floor(rate * len(ordered)))
                if flip_count > flag_count:
                    raise AssertionError("flip selection escaped the flagged pool")
                selected[rate].update(ordered[:flip_count])
            strata[f"{label}|{source}"] = {
                "eligible_rows": int(len(ordered)),
                "flagged_rows": int(flag_count),
                "flagged_fraction": float(flag_count / len(ordered)),
                "flip_rows_10pct": int(math.floor(0.10 * len(ordered))),
                "flip_rows_20pct": int(math.floor(0.20 * len(ordered))),
            }
    for rate in (0.10, 0.20):
        if not selected[rate].issubset(set(np.flatnonzero(flagged).tolist())):
            raise AssertionError(f"{rate:.0%} flip rows must be nested in the 40% flagged pool")
    if not selected[0.10].issubset(selected[0.20]):
        raise AssertionError("10% flip selection must be nested inside the 20% selection")
    return {
        "frame": frame,
        "eligible_mask": eligible,
        "flagged_mask": flagged,
        "selected_indices": selected,
        "strata": strata,
        "eligible_rows": int(eligible.sum()),
        "excluded_singletons": {label: int((frame.model.astype(str) == label).sum()) for label in SINGLETONS},
        "flagged_rows": int(flagged.sum()),
        "selected_rows": {str(rate): int(len(selected[rate])) for rate in selected},
        "seed": int(seed),
    }


def apply_noise_design(design: dict[str, Any], *, mechanism: str, flip_rate: float, flagged_weight: float) -> pd.DataFrame:
    """Return a fresh external-frame copy with deterministic label flips and weights."""
    if mechanism not in MECHANISMS:
        raise ValueError(f"unknown corruption mechanism: {mechanism}")
    if flip_rate not in FLIP_RATES or not 0.0 < flagged_weight <= 1.0:
        raise ValueError("flip rate or flagged-row weight is outside the registered grid")
    frame = design["frame"].copy(deep=True)
    original_labels = frame.model.astype(str).to_numpy(copy=True)
    labels = original_labels.copy()
    weights = np.ones(len(frame), dtype=np.float64)
    weights[np.asarray(design["flagged_mask"], dtype=bool)] = float(flagged_weight)
    if flip_rate:
        for index in sorted(design["selected_indices"][flip_rate]):
            source_label = str(original_labels[index])
            if mechanism == "uniform":
                candidates = [label for label in CANONICAL_LABELS if label != source_label]
            else:
                candidates = list(_family_siblings(source_label))
                if not candidates:
                    raise ValueError(f"eligible label {source_label} has no family sibling")
            choice = int(_stable_hash(design["seed"], frame.id.iloc[index], mechanism), 16) % len(candidates)
            labels[index] = candidates[choice]
    if np.any(labels != original_labels) and not np.all(design["flagged_mask"][labels != original_labels]):
        raise AssertionError("a simulated flip escaped the low-confidence flagged pool")
    if flip_rate == 0.0 and not np.array_equal(labels, original_labels):
        raise AssertionError("clean control must preserve every admitted external label")
    frame["model"] = labels
    frame["weight_multiplier"] = weights
    frame["is_low_confidence_flagged"] = np.asarray(design["flagged_mask"], dtype=bool)
    frame["simulated_flip"] = labels != original_labels
    frame["original_model"] = original_labels
    return frame


def _prediction_metrics(dev: pd.DataFrame, oof: pd.DataFrame, arm: str) -> dict[str, float]:
    probability = oof[[f"prob_{label}" for label in CANONICAL_LABELS]].to_numpy(dtype=np.float64)
    prediction = np.asarray(CANONICAL_LABELS, dtype=object)[probability.argmax(axis=1)]
    ba, macro_f1 = _class_balanced_metrics(dev.model.astype(str).tolist(), prediction.tolist())
    return {
        "balanced_accuracy_18": ba,
        "macro_f1_18": macro_f1,
        **_probability_metrics(dev.model.astype(str).tolist(), probability),
    }


def _b03_control_if_available(dev: pd.DataFrame, external: pd.DataFrame, *, seed: int) -> dict[str, Any]:
    """Run the registered B03 sparse control only when its local dependency exists."""
    if importlib.util.find_spec("sklearn") is None:
        return {"status": "SKIPPED_DEPENDENCY", "reason": "scikit-learn is not installed in the available local Python environments"}
    try:
        from sklearn.linear_model import LogisticRegression
        from ...baselines.common import protocol_config
        from ...baselines.m2_sparse import _pipeline_for
        from ...schema import CANONICAL_LABELS
    except Exception as exc:  # pragma: no cover - environment-specific dependency gate
        return {"status": "SKIPPED_DEPENDENCY", "reason": f"B03 imports unavailable: {type(exc).__name__}: {exc}"}

    config, _ = protocol_config()
    experiment = "B03_combined_sparse_xrtok_lr"
    exp_cfg = config["m2_sparse_experiments"][experiment]
    oof = np.zeros((len(dev), 18), dtype=np.float64)
    fold_rows = {}
    for fold in range(5):
        val_mask = dev.r06_dev_fold.to_numpy(dtype=int) == fold
        train_df = dev.loc[~val_mask].reset_index(drop=True)
        val_df = dev.loc[val_mask].reset_index(drop=True)
        train_texts = train_df.text.tolist() + external.text.tolist()
        train_labels = train_df.model.astype(str).tolist() + external.model.astype(str).tolist()
        weights = _balanced_sample_weights(train_df.model.astype(str).tolist(), external)
        pipeline = _pipeline_for(experiment, config["m2_sparse_experiments"])
        train_matrix = pipeline.fit_transform(train_texts)
        val_matrix = pipeline.transform(val_df.text.tolist())
        model = LogisticRegression(C=float(exp_cfg["C"]), max_iter=int(exp_cfg["max_iter"]), class_weight="balanced", solver="lbfgs", random_state=seed)
        model.fit(train_matrix, train_labels, sample_weight=weights)
        raw = model.predict_proba(val_matrix)
        ordered = np.zeros((len(val_df), 18), dtype=np.float64)
        for column, label in enumerate(model.classes_):
            ordered[:, CANONICAL_LABELS.index(str(label))] = raw[:, column]
        oof[np.flatnonzero(val_mask)] = ordered
        fold_rows[str(fold)] = {"train_rows": int(train_matrix.shape[0]), "validation_rows": int(val_matrix.shape[0])}
    labels = dev.model.astype(str).tolist()
    predicted = np.asarray(CANONICAL_LABELS, dtype=object)[oof.argmax(axis=1)].tolist()
    ba, macro_f1 = _class_balanced_metrics(labels, predicted)
    return {"status": "COMPLETED", "balanced_accuracy_18": ba, "macro_f1_18": macro_f1, **_probability_metrics(labels, oof), "folds": fold_rows}


def run_stress() -> dict[str, Any]:
    dev, external, split_sha = load_r06a_inputs()
    singleton_counts = {label: int((external.model.astype(str) == label).sum()) for label in SINGLETONS}
    eligible_rows = int(sum(len(external) - sum(singleton_counts.values()) for _ in [0]))
    scenario_results: list[dict[str, Any]] = []
    selection_audit: dict[str, Any] = {}
    b03_results: list[dict[str, Any]] = []
    aggregate_results: list[dict[str, Any]] = []

    for seed in SEEDS:
        design = noise_design(external, seed)
        selection_audit[str(seed)] = {
            "eligible_rows": design["eligible_rows"],
            "excluded_singletons": design["excluded_singletons"],
            "flagged_rows": design["flagged_rows"],
            "selected_flip_rows": design["selected_rows"],
            "strata": design["strata"],
        }
        for weight in FLAGGED_WEIGHTS:
            condition_frames: dict[tuple[str, float], pd.DataFrame] = {}
            clean_external = apply_noise_design(design, mechanism="sibling", flip_rate=0.0, flagged_weight=weight)
            condition_frames[("clean", 0.0)] = clean_external
            print(f"R06A stress seed={seed} weight={weight:.1f} clean control", flush=True)
            clean_oof, _ = run_unit("byte", dev, clean_external, split_sha, save=False, arms=STRESS_ARMS)
            for arm in STRESS_ARMS:
                clean_metrics = _prediction_metrics(dev, clean_oof[arm], arm)
                scenario_results.append({
                    "seed": seed,
                    "flagged_row_weight": weight,
                    "mechanism": "clean",
                    "flip_rate": 0.0,
                    "model": f"byte_{arm}_TB",
                    **clean_metrics,
                    "flagged_rows": int(design["flagged_rows"]),
                    "flipped_rows": 0,
                    "eligible_rows": design["eligible_rows"],
                })
            clean_b03 = _b03_control_if_available(dev, clean_external, seed=seed)
            b03_results.append({"seed": seed, "flagged_row_weight": weight, "mechanism": "clean", "flip_rate": 0.0, **clean_b03})

            for mechanism in MECHANISMS:
                for flip_rate in (0.10, 0.20):
                    noisy_external = apply_noise_design(design, mechanism=mechanism, flip_rate=flip_rate, flagged_weight=weight)
                    condition_frames[(mechanism, flip_rate)] = noisy_external
                    print(f"R06A stress seed={seed} weight={weight:.1f} mechanism={mechanism} flips={flip_rate:.0%}", flush=True)
                    noisy_oof, _ = run_unit("byte", dev, noisy_external, split_sha, save=False, arms=STRESS_ARMS)
                    for arm in STRESS_ARMS:
                        metrics = _prediction_metrics(dev, noisy_oof[arm], arm)
                        n_flips = int(noisy_external.simulated_flip.sum())
                        scenario_results.append({
                            "seed": seed,
                            "flagged_row_weight": weight,
                            "mechanism": mechanism,
                            "flip_rate": flip_rate,
                            "model": f"byte_{arm}_TB",
                            **metrics,
                            "flagged_rows": int(design["flagged_rows"]),
                            "flipped_rows": n_flips,
                            "eligible_rows": design["eligible_rows"],
                        })
                    if flip_rate == 0.20 and mechanism == "sibling":
                        sibling_b03 = _b03_control_if_available(dev, noisy_external, seed=seed)
                        b03_results.append({"seed": seed, "flagged_row_weight": weight, "mechanism": mechanism, "flip_rate": flip_rate, **sibling_b03})

            clean_lookup = {row["model"]: row for row in scenario_results if row["seed"] == seed and row["flagged_row_weight"] == weight and row["mechanism"] == "clean"}
            for row in scenario_results:
                if row["seed"] != seed or row["flagged_row_weight"] != weight or row["mechanism"] == "clean":
                    continue
                baseline_row = clean_lookup[row["model"]]
                row["ba_degradation"] = baseline_row["balanced_accuracy_18"] - row["balanced_accuracy_18"]
                row["logloss_increase"] = row["multi_class_log_loss"] - baseline_row["multi_class_log_loss"]
            for mechanism in MECHANISMS:
                for flip_rate in (0.10, 0.20):
                    c0 = next(row for row in scenario_results if row["seed"] == seed and row["flagged_row_weight"] == weight and row["mechanism"] == mechanism and row["flip_rate"] == flip_rate and row["model"] == "byte_C0_TB")
                    c1n = next(row for row in scenario_results if row["seed"] == seed and row["flagged_row_weight"] == weight and row["mechanism"] == mechanism and row["flip_rate"] == flip_rate and row["model"] == "byte_C1n_TB")
                    aggregate_results.append({
                        "seed": seed,
                        "flagged_row_weight": weight,
                        "mechanism": mechanism,
                        "flip_rate": flip_rate,
                        "D_C0_minus_D_C1n": c0["ba_degradation"] - c1n["ba_degradation"],
                        "D_C0": c0["ba_degradation"],
                        "D_C1n": c1n["ba_degradation"],
                    })

    summary_by_condition = []
    for model in ("byte_C0_TB", "byte_C1n_TB"):
        for mechanism in MECHANISMS:
            for flip_rate in (0.10, 0.20):
                for weight in FLAGGED_WEIGHTS:
                    rows = [row for row in scenario_results if row["model"] == model and row["mechanism"] == mechanism and row["flip_rate"] == flip_rate and row["flagged_row_weight"] == weight]
                    for metric in ("ba_degradation", "logloss_increase"):
                        values = np.asarray([row[metric] for row in rows], dtype=np.float64)
                        summary_by_condition.append({
                            "model": model,
                            "mechanism": mechanism,
                            "flip_rate": flip_rate,
                            "flagged_row_weight": weight,
                            "metric": metric,
                            "mean": float(values.mean()),
                            "std_seed": float(values.std(ddof=1)),
                            "n_seeds": int(len(values)),
                        })
    robustness_summary = []
    for mechanism in MECHANISMS:
        for flip_rate in (0.10, 0.20):
            for weight in FLAGGED_WEIGHTS:
                rows = [row for row in aggregate_results if row["mechanism"] == mechanism and row["flip_rate"] == flip_rate and row["flagged_row_weight"] == weight]
                values = np.asarray([row["D_C0_minus_D_C1n"] for row in rows], dtype=np.float64)
                robustness_summary.append({
                    "mechanism": mechanism,
                    "flip_rate": flip_rate,
                    "flagged_row_weight": weight,
                    "mean_D_C0_minus_D_C1n": float(values.mean()),
                    "std_seed": float(values.std(ddof=1)),
                    "n_seeds": int(len(values)),
                })

    b03_status = "COMPLETED" if b03_results and all(row["status"] == "COMPLETED" for row in b03_results) else "SKIPPED_DEPENDENCY"
    summary = {
        "format": "r06a_label_noise_stress_v1",
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
        "clean_dev_rows": int(len(dev)),
        "clean_dev_prompts": int(dev.prompt_id.nunique()),
        "admitted_p1_p2_rows": int(len(external)),
        "eligible_external_rows": eligible_rows,
        "eligible_classes": [label for label in CANONICAL_LABELS if label not in SINGLETONS],
        "excluded_singletons": singleton_counts,
        "flag_rate": FLAG_RATE,
        "seeds": list(SEEDS),
        "flip_rates": list(FLIP_RATES),
        "flagged_row_weights": list(FLAGGED_WEIGHTS),
        "mechanisms": list(MECHANISMS),
        "selection_rule": "SHA-256 priority within seed x original model x P1/P2; ceil(40% N) flagged; floor(q N) flipped, nested by priority",
        "weight_rule": "within each post-flip class, flagged multiplier w and unflagged multiplier 1 are normalized to external mass 1; official mass is 2",
        "selection_audit": selection_audit,
        "per_seed_results": scenario_results,
        "aggregate_degradation": summary_by_condition,
        "robustness_contrast_D_C0_minus_D_C1n": robustness_summary,
        "b03_control_status": b03_status,
        "b03_control_results": b03_results,
        "b03_control_note": "B03 reports native probability predictions; its run is skipped when local scikit-learn is unavailable.",
    }
    STRESS_ROOT.mkdir(parents=True, exist_ok=True)
    STRESS_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    _write_json(STRESS_ROOT / "summary.json", summary)
    _write_csv(STRESS_ROOT / "per_seed_results.csv", scenario_results)
    _write_csv(STRESS_ROOT / "aggregate_degradation.csv", summary_by_condition)
    _write_csv(STRESS_ROOT / "robustness_contrast.csv", robustness_summary)
    _write_csv(STRESS_ROOT / "b03_control.csv", b03_results)
    _write_json(STRESS_ROOT / "run_manifest.json", {
        "experiment_id": "NTL-R06A_STRESS_label_noise",
        "summary_file": "summary.json",
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": split_sha,
        "clean_m7c0_artifacts_touched": False,
    })
    _write_json(STRESS_ARTIFACTS / "stress_label_noise_summary.json", summary)
    _write_csv(STRESS_ARTIFACTS / "stress_label_noise_summary.csv", summary_by_condition)
    _write_csv(STRESS_ARTIFACTS / "stress_label_noise_per_seed.csv", scenario_results)
    print(json.dumps({
        "eligible_external_rows": eligible_rows,
        "excluded_singletons": singleton_counts,
        "aggregate_degradation": summary_by_condition,
        "robustness_contrast_D_C0_minus_D_C1n": robustness_summary,
        "b03_control_status": b03_status,
    }, sort_keys=True, allow_nan=False))
    return summary


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args(argv)
    if args.no_save:
        raise ValueError("stress-test outputs are required and cannot be disabled")
    run_stress()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
