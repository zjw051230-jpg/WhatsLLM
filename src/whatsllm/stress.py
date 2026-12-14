"""Deterministic metadata-only stress fixtures; no models are fitted or scored."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .lockbox import reject_legacy_cache_path
from .metrics import evaluate_predictions, validate_oof_contract, validate_probability_matrix
from .schema import (
    CANONICAL_LABELS,
    LABEL_TO_FAMILY,
    DataContractError,
    EvaluationContractError,
    LockboxAccessError,
)
from .split import generate_split


STRESS_SEED = 20261207


def _validated_dev_meta(dev_meta_df: pd.DataFrame, *, require_text: bool = False) -> pd.DataFrame:
    required = {"id", "prompt_id", "model"}
    if require_text:
        required.add("text")
    if not isinstance(dev_meta_df, pd.DataFrame) or not required.issubset(dev_meta_df.columns):
        raise DataContractError(
            f"Dev metadata must contain {sorted(required)}"
        )
    if dev_meta_df[list(required)].isna().any().any():
        raise DataContractError("Dev metadata contains null values")
    if dev_meta_df["id"].astype(str).duplicated().any():
        raise DataContractError("Dev metadata contains duplicate IDs")
    if dev_meta_df["model"].map(lambda value: not isinstance(value, str)).any():
        raise DataContractError("Dev metadata labels must be strings")
    unknown = sorted(set(dev_meta_df["model"]).difference(CANONICAL_LABELS))
    if unknown:
        raise DataContractError(f"Dev metadata has unknown labels: {unknown}")
    missing = sorted(set(CANONICAL_LABELS).difference(set(dev_meta_df["model"])))
    if missing:
        raise DataContractError(f"Dev metadata is missing canonical labels: {missing}")
    if require_text and dev_meta_df["text"].map(lambda value: not isinstance(value, str)).any():
        raise DataContractError("Dev metadata text values must be strings")
    return dev_meta_df.reset_index(drop=True)


def _label_probabilities(
    alpha: float, seed: int
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    families = sorted(set(LABEL_TO_FAMILY.values()))
    family_labels = {
        family: [label for label in CANONICAL_LABELS if LABEL_TO_FAMILY[label] == family]
        for family in families
    }
    rng = np.random.default_rng(seed + int(round(alpha * 100)))
    family_mix = rng.dirichlet(np.full(len(families), alpha, dtype=float))
    family_probabilities = {
        family: float(probability)
        for family, probability in zip(families, family_mix)
    }
    sibling_mix: dict[str, dict[str, float]] = {}
    for family in families:
        labels = family_labels[family]
        values = rng.dirichlet(np.full(len(labels), alpha, dtype=float))
        sibling_mix[family] = {
            label: float(value) for label, value in zip(labels, values)
        }
    return family_probabilities, sibling_mix


def generate_prior_shift_scenarios(
    dev_meta_df: pd.DataFrame,
    *,
    alphas: Sequence[float] = (0.5, 1.0, 2.0),
    seed: int = STRESS_SEED,
    n_synthetic_rows: int = 1800,
) -> dict[str, Any]:
    """Draw deterministic shifts in both family mix and within-family mix."""

    dev = _validated_dev_meta(dev_meta_df)
    if n_synthetic_rows <= 0 or any(float(alpha) <= 0 for alpha in alphas):
        raise DataContractError("Dirichlet alpha and synthetic row count must be positive")
    scenarios = []
    for alpha in alphas:
        family_mix, sibling_mix = _label_probabilities(float(alpha), seed)
        label_probability = {
            label: family_mix[LABEL_TO_FAMILY[label]]
            * sibling_mix[LABEL_TO_FAMILY[label]][label]
            for label in CANONICAL_LABELS
        }
        ordered_probabilities = np.array(
            [label_probability[label] for label in CANONICAL_LABELS], dtype=float
        )
        counts = np.random.default_rng(seed + int(round(float(alpha) * 1000))).multinomial(
            n_synthetic_rows, ordered_probabilities
        )
        scenarios.append(
            {
                "alpha": float(alpha),
                "family_mix": family_mix,
                "within_family_sibling_mix": sibling_mix,
                "synthetic_class_counts": {
                    label: int(count)
                    for label, count in zip(CANONICAL_LABELS, counts)
                },
            }
        )
    return {
        "seed": int(seed),
        "n_synthetic_rows_per_scenario": int(n_synthetic_rows),
        "dev_rows_used_for_metadata_validation": int(len(dev)),
        "scenarios": scenarios,
        "scope": "Synthetic prior-shift fixture only; no fitting, clustering, or scoring.",
    }


def generate_incomplete_group_scenarios(
    dev_meta_df: pd.DataFrame,
    *,
    cluster_sizes: Sequence[int] = (1, 2, 4, 8),
    seed: int = STRESS_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Resample raw Dev rows before hypothetical blind clustering.

    The inference frame deliberately omits ``prompt_id`` and labels.  The
    paired audit frame retains the true prompt IDs for fixture verification.
    """

    dev = _validated_dev_meta(dev_meta_df, require_text=True)
    sizes = tuple(int(size) for size in cluster_sizes)
    if not sizes or any(size <= 0 for size in sizes):
        raise DataContractError("cluster_sizes must contain positive integers")
    rng = np.random.default_rng(seed)
    prompt_ids = sorted(dev["prompt_id"].astype(str).unique().tolist())
    rows_by_prompt = {
        prompt: np.flatnonzero(dev["prompt_id"].astype(str).to_numpy() == prompt)
        for prompt in prompt_ids
    }
    if len(prompt_ids) < 16:
        raise DataContractError("incomplete-group fixtures require at least 16 distinct Dev prompts")
    inference_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    inference_index = 0
    group_counter = 0

    def add_group(scenario_name: str, true_prompt: str, group_size: int, eligible: np.ndarray, *, replace: bool) -> None:
        nonlocal inference_index, group_counter
        selected = rng.choice(eligible, size=group_size, replace=replace)
        audit_group_id = f"audit-group-{group_counter:06d}"
        group_counter += 1
        for row_number, selected_index in enumerate(selected):
            row = dev.iloc[int(selected_index)]
            if str(row["prompt_id"]) != true_prompt:
                raise AssertionError("group sampler crossed true prompt IDs")
            row_id = f"stress-{inference_index:06d}"
            inference_index += 1
            inference_rows.append(
                {
                    "scenario_id": scenario_name,
                    "inference_row_id": row_id,
                    "text": row["text"],
                    "row_local_fallback_required": bool(group_size == 1),
                }
            )
            audit_rows.append(
                {
                    "scenario_id": scenario_name,
                    "inference_row_id": row_id,
                    "audit_group_id": audit_group_id,
                    "prompt_id": str(row["prompt_id"]),
                    "model": row["model"],
                    "group_size": int(group_size),
                    "group_row_index": int(row_number),
                }
            )

    for size in sizes:
        eligible_prompts = [p for p in prompt_ids if len(rows_by_prompt[str(p)]) >= size]
        if len(eligible_prompts) < 16:
            raise DataContractError(f"uniform small-group fixtures need 16 prompts with at least {size} rows")
        sampled_prompts = rng.choice(eligible_prompts, size=16, replace=False)
        for group_index, prompt in enumerate(sampled_prompts):
            eligible = rows_by_prompt[str(prompt)]
            add_group(f"uniform_n{size}", str(prompt), size, eligible, replace=False)

    mixed_sizes = [sizes[index % len(sizes)] for index in range(32)]
    for group_size in mixed_sizes:
        eligible_prompts = [p for p in prompt_ids if len(rows_by_prompt[str(p)]) >= group_size]
        if not eligible_prompts:
            raise DataContractError(f"no prompt has at least {group_size} distinct rows for mixed_sizes")
        prompt = str(rng.choice(eligible_prompts))
        add_group("mixed_sizes", prompt, group_size, rows_by_prompt[prompt], replace=False)

    sibling_sizes = [sizes[index % len(sizes)] for index in range(32)]
    for group_size in sibling_sizes:
        eligible_prompts = [p for p in prompt_ids if len(rows_by_prompt[str(p)]) >= group_size]
        if not eligible_prompts:
            raise DataContractError(f"no prompt has at least {group_size} distinct rows for sibling_heavy")
        prompt = str(rng.choice(eligible_prompts))
        prompt_rows = rows_by_prompt[prompt]
        family = str(rng.choice(sorted(set(LABEL_TO_FAMILY.values()))))
        labels = dev.iloc[prompt_rows]["model"].to_numpy()
        eligible = prompt_rows[
            np.asarray([LABEL_TO_FAMILY[str(label)] == family for label in labels], dtype=bool)
        ]
        if len(eligible) >= group_size:
            add_group("sibling_heavy", prompt, group_size, eligible, replace=False)
        else:
            remaining = np.setdiff1d(prompt_rows, eligible, assume_unique=False)
            need = group_size - len(eligible)
            if len(remaining) < need:
                raise DataContractError(f"prompt {prompt!r} has fewer than {group_size} distinct rows")
            extra = rng.choice(remaining, size=need, replace=False)
            combined = np.concatenate([eligible, extra])
            add_group("sibling_heavy", prompt, group_size, combined, replace=False)

    inference_df = pd.DataFrame(inference_rows)
    audit_meta_df = pd.DataFrame(audit_rows)
    validate_inference_input(inference_df)
    singleton_ids = set(
        audit_meta_df.loc[audit_meta_df["group_size"] == 1, "inference_row_id"]
    )
    singleton_flags = set(
        inference_df.loc[
            inference_df["inference_row_id"].isin(singleton_ids)
            & inference_df["row_local_fallback_required"],
            "inference_row_id",
        ]
    )
    if singleton_ids != singleton_flags:
        raise AssertionError("singleton rows must require the row-local fallback")
    singleton_groups = audit_meta_df.loc[audit_meta_df["group_size"] == 1]
    for scenario_name in (f"uniform_n{size}" for size in sizes if size == 1):
        scenario_singletons = singleton_groups.loc[singleton_groups["scenario_id"] == scenario_name]
        if len(scenario_singletons) != 16 or scenario_singletons["audit_group_id"].nunique() != 16:
            raise AssertionError("uniform singleton scenario must contain 16 distinct one-row groups")
    if audit_meta_df["audit_group_id"].nunique() != group_counter:
        raise AssertionError("audit_group_id values must identify exactly one sampled group")
    prompt_counts_per_group = audit_meta_df.groupby("audit_group_id")["prompt_id"].nunique()
    if not (prompt_counts_per_group == 1).all():
        raise AssertionError("each sampled group must contain rows from one true prompt")
    if "prompt_id" in inference_df.columns:
        raise AssertionError("prompt_id leaked into inference fixture")
    return inference_df, audit_meta_df


def validate_inference_input(inference_df: pd.DataFrame) -> None:
    """Reject all truth, grouping, target, and split metadata from blind input."""

    if not isinstance(inference_df, pd.DataFrame):
        raise DataContractError("inference input must be a DataFrame")
    forbidden_names = {
        "prompt_id", "true_prompt_id", "audit_group_id", "group_id",
        "candidate_group_id", "model", "label", "y_true", "target",
        "partition", "dev_fold",
    }
    normalized_columns = [str(column).strip().casefold() for column in inference_df.columns]
    forbidden_columns = sorted({column for column in normalized_columns if column in forbidden_names})
    if forbidden_columns:
        raise DataContractError(
            f"inference input contains forbidden prompt metadata: {sorted(forbidden_columns)}"
        )
    if "row_local_fallback_required" in inference_df.columns:
        flags = inference_df["row_local_fallback_required"]
        if flags.isna().any() or not flags.map(lambda value: isinstance(value, (bool, np.bool_))).all():
            raise DataContractError("row-local fallback flags must be non-null booleans")


def _text_word_counts(texts: Iterable[str]) -> np.ndarray:
    return np.asarray([len(str(text).split()) for text in texts], dtype=int)


def _top_family_rates(frame: pd.DataFrame) -> dict[str, float]:
    if frame.empty:
        return {}
    families = frame["model"].map(LABEL_TO_FAMILY)
    counts = families.value_counts(normalize=True).sort_index()
    return {str(key): float(value) for key, value in counts.items()}


def generate_composite_shift_fixture(
    dev_meta_df: pd.DataFrame,
    *,
    seed: int = STRESS_SEED,
    alpha: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply prior weighting, long-biased selection, then incomplete subsampling."""
    dev = _validated_dev_meta(dev_meta_df, require_text=True).copy().reset_index(drop=True)
    family_mix, sibling_mix = _label_probabilities(alpha, seed)
    label_probs = {
        label: family_mix[LABEL_TO_FAMILY[label]] * sibling_mix[LABEL_TO_FAMILY[label]][label]
        for label in CANONICAL_LABELS
    }
    unique_prompts = sorted(dev["prompt_id"].astype(str).unique().tolist())
    if len(unique_prompts) < 16:
        raise DataContractError("composite stress fixture requires at least 16 prompts")
    prompt_to_indices = {
        prompt: np.flatnonzero(dev["prompt_id"].astype(str).to_numpy() == prompt)
        for prompt in unique_prompts
    }
    rng = np.random.default_rng(seed)
    sampled_prompts = rng.choice(unique_prompts, size=16, replace=False)
    group_sizes = (1, 2, 4, 8) * 4
    inference_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    output_row = 0
    for group_index, (prompt_value, group_size) in enumerate(zip(sampled_prompts, group_sizes)):
        prompt = str(prompt_value)
        prompt_indices = prompt_to_indices[prompt]
        prompt_frame = dev.iloc[prompt_indices]
        row_weights = np.asarray([label_probs[str(label)] for label in prompt_frame["model"]], dtype=float)
        row_weights /= row_weights.sum()

        # Stage 1: draw distinct candidates under the predeclared shifted family/sibling prior.
        stage1_size = min(12, len(prompt_indices))
        candidate_positions = rng.choice(
            len(prompt_indices), size=stage1_size, replace=False, p=row_weights
        )
        candidate_indices = prompt_indices[candidate_positions]
        candidate_words = _text_word_counts(dev.iloc[candidate_indices]["text"])

        # Stage 2: select the longest candidates from that same prompt-local candidate set.
        order = np.argsort(candidate_words, kind="mergesort")
        keep_long = min(8, len(order))
        long_candidate_indices = candidate_indices[order[-keep_long:]]

        # Stage 3: subsample the same selected candidates into an incomplete group.
        final_positions = rng.choice(len(long_candidate_indices), size=group_size, replace=False)
        audit_group_id = f"composite-group-{group_index:04d}"
        for position in final_positions:
            row = dev.iloc[int(long_candidate_indices[int(position)])]
            if str(row["prompt_id"]) != prompt:
                raise AssertionError("composite shift stages crossed true prompt IDs")
            inference_id = f"composite-row-{output_row:05d}"
            output_row += 1
            inference_rows.append(
                {
                    "scenario_id": "composite_prior_long_incomplete",
                    "inference_row_id": inference_id,
                    "text": row["text"],
                    "row_local_fallback_required": bool(group_size == 1),
                }
            )
            audit_rows.append(
                {
                    "scenario_id": "composite_prior_long_incomplete",
                    "inference_row_id": inference_id,
                    "audit_group_id": audit_group_id,
                    "prompt_id": prompt,
                    "model": str(row["model"]),
                    "group_size": int(group_size),
                    "word_count": int(len(str(row["text"]).split())),
                    "prior_target_probability": float(label_probs[str(row["model"])]),
                }
            )
    inference_df = pd.DataFrame(inference_rows)
    audit_df = pd.DataFrame(audit_rows)
    validate_inference_input(inference_df)
    if audit_df["audit_group_id"].nunique() != 16:
        raise AssertionError("composite fixture group IDs must be globally unique")
    if not (audit_df.groupby("audit_group_id")["prompt_id"].nunique() == 1).all():
        raise AssertionError("composite fixture groups must be prompt-local")
    if not (audit_df.groupby("audit_group_id").size().sort_values().to_numpy() == np.sort(group_sizes)).all():
        raise AssertionError("composite fixture group sizes differ from predeclared plan")
    return inference_df, audit_df


def generate_length_and_composite_shift_scenarios(
    dev_meta_df: pd.DataFrame,
    *,
    seed: int = STRESS_SEED,
) -> dict[str, Any]:
    """Describe short/long biased selections and a deterministic composite."""

    dev = _validated_dev_meta(dev_meta_df, require_text=True).copy()
    dev["word_count"] = _text_word_counts(dev["text"])
    if len(dev) < 18:
        raise DataContractError("length-shift fixture requires at least 18 Dev rows")
    rng = np.random.default_rng(seed)
    n_select = min(len(dev), max(18, int(round(0.6 * len(dev)))))

    def biased_sample(short: bool) -> pd.DataFrame:
        order = np.argsort(dev["word_count"].to_numpy(), kind="mergesort")
        weights = np.linspace(2.0, 0.25, len(order)) if short else np.linspace(0.25, 2.0, len(order))
        weights = weights / weights.sum()
        selected = rng.choice(order, size=n_select, replace=False, p=weights)
        return dev.iloc[selected]

    short_frame = biased_sample(short=True)
    long_frame = biased_sample(short=False)
    prior = generate_prior_shift_scenarios(
        dev, alphas=(0.5,), seed=seed, n_synthetic_rows=n_select
    )["scenarios"][0]
    composite_inference, composite_audit = generate_composite_shift_fixture(
        dev, seed=seed, alpha=0.5
    )
    return {
        "seed": int(seed),
        "short_biased": {
            "n_rows": int(len(short_frame)),
            "mean_words": float(short_frame["word_count"].mean()),
            "median_words": float(short_frame["word_count"].median()),
            "family_mix": _top_family_rates(short_frame),
        },
        "long_biased": {
            "n_rows": int(len(long_frame)),
            "mean_words": float(long_frame["word_count"].mean()),
            "median_words": float(long_frame["word_count"].median()),
            "family_mix": _top_family_rates(long_frame),
        },
        "composite_prior_length_incomplete_group": {
            "prior_alpha": 0.5,
            "prior_family_mix": prior["family_mix"],
            "prior_within_family_sibling_mix": prior["within_family_sibling_mix"],
            "length_bias": "long",
            "incomplete_group_sizes": [1, 2, 4, 8],
            "sequential_stages": ["family_and_sibling_prior_weighted_draw", "long_biased_selection", "incomplete_prompt_group_subsampling"],
            "inference_rows": int(len(composite_inference)),
            "audit_prompt_clusters": int(composite_audit["prompt_id"].nunique()),
            "audit_group_count": int(composite_audit["audit_group_id"].nunique()),
            "group_sizes": sorted(int(value) for value in composite_audit.groupby("audit_group_id").size().unique()),
            "combined_mean_words": float(_text_word_counts(composite_inference["text"]).mean()),
            "family_mix": _top_family_rates(composite_audit.rename(columns={"model": "model"})),
            "all_three_shifts_applied_to_same_rows": True,
        },
        "scope": "Dev-only deterministic stress fixture; no training or model scores.",
    }


def _synthetic_official_frame() -> pd.DataFrame:
    rows = []
    prompts = [f"prompt-{prompt_index:03d}" for prompt_index in range(150)]
    prompt_order = sorted(
        prompts,
        key=lambda prompt: (
            hashlib.sha256(f"NTL-R03-PROSPECTIVE-LOCKBOX-V1::{prompt}".encode("utf-8")).hexdigest(),
            prompt,
        ),
    )
    one_row_short_prompt = prompt_order[30]
    for prompt_index in range(150):
        for label_index, label in enumerate(CANONICAL_LABELS):
            prompt_id = f"prompt-{prompt_index:03d}"
            if prompt_id == one_row_short_prompt and label_index == 0:
                continue
            rows.append(
                {
                    "id": f"synthetic-{prompt_index:03d}-{label_index:02d}",
                    "prompt_id": prompt_id,
                    "text": f"Synthetic text for class {label_index} and prompt {prompt_index}.",
                    "model": label,
                }
            )
    return pd.DataFrame(rows, columns=["id", "prompt_id", "text", "model"])


def run_negative_failure_injection_suite() -> dict[str, Any]:
    """Exercise fail-closed guards on deterministic synthetic fixtures only."""

    checks: list[dict[str, Any]] = []

    def expect_rejection(name: str, callback: Any, expected: tuple[type[Exception], ...]) -> None:
        try:
            callback()
        except expected as exc:
            checks.append({"name": name, "passed": True, "rejected_by": type(exc).__name__})
        else:
            checks.append({"name": name, "passed": False, "rejected_by": None})

    synthetic = _synthetic_official_frame()
    illegal_label = synthetic.copy()
    illegal_label.loc[0, "model"] = "unknown-label"
    expect_rejection(
        "illegal_label",
        lambda: _validate_synthetic_train(illegal_label),
        (DataContractError,),
    )
    duplicate_id = synthetic.copy()
    duplicate_id.loc[1, "id"] = duplicate_id.loc[0, "id"]
    expect_rejection(
        "duplicate_id",
        lambda: _validate_synthetic_train(duplicate_id),
        (DataContractError,),
    )

    two_ids = ["row-a", "row-b"]
    matrix = np.zeros((2, len(CANONICAL_LABELS)), dtype=float)
    matrix[0, 0] = 1.0
    matrix[1, 1] = 1.0
    aligned = validate_probability_matrix(
        matrix,
        ids=["row-b", "row-a"],
        expected_ids=two_ids,
        label_order=CANONICAL_LABELS,
    )
    if not np.array_equal(aligned, matrix[::-1]):
        checks.append({"name": "shuffled_ids_align_by_id", "passed": False})
    else:
        checks.append({"name": "shuffled_ids_align_by_id", "passed": True})

    wrong_id_predictions = pd.DataFrame(
        {"id": ["row-a", "row-a"], "model": [CANONICAL_LABELS[0], CANONICAL_LABELS[1]]}
    )
    truth_two = pd.DataFrame(
        {"id": ["row-a", "row-b"], "prompt_id": ["p1", "p2"], "model": list(CANONICAL_LABELS[:2])}
    )
    expect_rejection(
        "shuffled_id_mismatch",
        lambda: evaluate_predictions(truth_two, wrong_id_predictions),
        (EvaluationContractError,),
    )

    incomplete_truth = pd.DataFrame(
        {"id": [f"missing-{index}" for index in range(17)], "model": list(CANONICAL_LABELS[:17])}
    )
    expect_rejection(
        "missing_class",
        lambda: evaluate_predictions(
            incomplete_truth,
            incomplete_truth[["id", "model"]].copy(),
        ),
        (EvaluationContractError,),
    )

    with tempfile.TemporaryDirectory(prefix="ntl-r03-stress-") as temp_name:
        temp_dir = Path(temp_name)
        train_path = temp_dir / "train.csv"
        split_dir = temp_dir / "artifacts"
        synthetic.to_csv(train_path, index=False, lineterminator="\n")
        from .split import write_split_artifacts

        write_split_artifacts(train_path, artifact_dir=split_dir)
        split_path = split_dir / "split_assignments.csv"
        assignments = pd.read_csv(split_path, dtype=str, keep_default_na=False)
        assignments["dev_fold"] = assignments["dev_fold"].astype(int)
        dev_assignments = assignments.loc[assignments["partition"] == "dev"]
        truth_map = synthetic.set_index("id")["model"]
        prompt_map = synthetic.set_index("id")["prompt_id"]
        oof = dev_assignments.copy()
        oof["model"] = oof["id"].map(truth_map)
        for column_index, label in enumerate(CANONICAL_LABELS):
            oof[f"prob_{label}"] = 1.0 / len(CANONICAL_LABELS)
        oof["prompt_id"] = oof["id"].map(prompt_map)
        oof = oof[["id", "prompt_id", "dev_fold", "model"] + [f"prob_{label}" for label in CANONICAL_LABELS]]
        provenance = {
            "folds": {
                str(fold): {"fit_scope": "train_fold_only", "model_id": f"synthetic_fold_{fold}"}
                for fold in range(5)
            }
        }

        lockbox_row = assignments.loc[
            assignments["partition"] == "prospective_lockbox"
        ].iloc[0]
        leaked = oof.iloc[1:].copy()
        replacement = lockbox_row.to_dict()
        for column in (f"prob_{label}" for label in CANONICAL_LABELS):
            replacement[column] = 1.0 / len(CANONICAL_LABELS)
        replacement["model"] = truth_map.loc[replacement["id"]]
        replacement["prompt_id"] = prompt_map.loc[replacement["id"]]
        leaked = pd.concat([leaked, pd.DataFrame([replacement])], ignore_index=True)
        expect_rejection(
            "lockbox_id_in_oof",
            lambda: validate_oof_contract(
                leaked,
                str(split_path),
                provenance,
                _train_csv=train_path,
            ),
            (EvaluationContractError,),
        )

        crossing = oof.copy()
        first_fold = int(crossing.iloc[0]["dev_fold"])
        crossing.loc[crossing.index[0], "dev_fold"] = (first_fold + 1) % 5
        expect_rejection(
            "fold_crossing",
            lambda: validate_oof_contract(
                crossing,
                str(split_path),
                provenance,
                _train_csv=train_path,
            ),
            (EvaluationContractError,),
        )

    valid_id = ["one-row"]
    valid_probs = np.full((1, len(CANONICAL_LABELS)), 1.0 / len(CANONICAL_LABELS))
    invalid_cases = {
        "nan_probability": np.where(np.indices(valid_probs.shape)[1] == 0, np.nan, valid_probs),
        "infinite_probability": np.where(np.indices(valid_probs.shape)[1] == 0, np.inf, valid_probs),
        "negative_probability": np.where(np.indices(valid_probs.shape)[1] == 0, -0.01, valid_probs),
        "non_unit_probability_sum": valid_probs * 0.8,
    }
    for name, candidate in invalid_cases.items():
        expect_rejection(
            name,
            lambda candidate=candidate: validate_probability_matrix(
                candidate, valid_id, valid_id, CANONICAL_LABELS
            ),
            (EvaluationContractError,),
        )
    expect_rejection(
        "wrong_label_order",
        lambda: validate_probability_matrix(
            valid_probs, valid_id, valid_id, tuple(reversed(CANONICAL_LABELS))
        ),
        (EvaluationContractError,),
    )
    expect_rejection(
        "prompt_id_in_inference_input",
        lambda: _reject_inference_prompt_id(),
        (DataContractError,),
    )
    expect_rejection(
        "legacy_cache_path",
        lambda: reject_legacy_cache_path("reproduction/runs/NTL-R01/cache.pkl"),
        (LockboxAccessError,),
    )

    failed = [check["name"] for check in checks if not check["passed"]]
    if failed:
        raise AssertionError(f"stress failure-injection checks did not fail closed: {failed}")
    return {
        "seed": STRESS_SEED,
        "n_checks": len(checks),
        "n_passed": sum(bool(check["passed"]) for check in checks),
        "checks": checks,
        "scope": "Synthetic contract checks only; no training, clustering, or model scoring.",
    }


def _validate_synthetic_train(frame: pd.DataFrame) -> None:
    from .schema import validate_official_train_df

    validate_official_train_df(frame, strict_contract=False)


def _reject_inference_prompt_id() -> None:
    validate_inference_input(pd.DataFrame({"text": ["synthetic"], "prompt_id": ["p1"]}))
