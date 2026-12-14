"""Track S: affine source adaptation and fold-local length diagnostics.

The module is deliberately in-memory only. It consumes frozen 296-D rows and
metadata, and never persists passages or has import-time I/O.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.experiments.r10 import contracts


N_CLASSES = 18
Z_WIDTH = 296
AFFINE_WIDTH = Z_WIDTH + 1
AFFINE_PARAMETER_COUNT = N_CLASSES * AFFINE_WIDTH
S_DOMAIN_PARAMETER_COUNT = 3 * AFFINE_PARAMETER_COUNT
BASE_SEED = 20261207
DEFAULT_STEPS = 100
DEFAULT_LEARNING_RATE = 0.005
SCOPE_TAG = contracts.SCOPE_TAG
SUBMISSION_CLEARANCE = contracts.SUBMISSION_CLEARANCE
PROBABILITY_COLUMNS = tuple(f"p_{index:02d}" for index in range(N_CLASSES))
LABEL_PROBABILITY_COLUMNS = tuple(f"prob_{label}" for label in contracts.CANONICAL_LABELS)
_LABEL_INDEX = {label: index for index, label in enumerate(contracts.CANONICAL_LABELS)}
_LABEL_GROUP = {
    contracts.CANONICAL_LABELS[index]: group
    for group, indices in contracts.GROUP_INDICES.items()
    for index in indices
}


@dataclass(frozen=True)
class TrackSModel:
    """A fitted affine head; private arrays are zero for the pooled controls."""

    model_id: str
    shared_affine: np.ndarray
    official_private_affine: np.ndarray
    external_private_affine: np.ndarray
    fit_ids: tuple[str, ...]
    carrier_fit_ids: tuple[str, ...]
    fit_code: int
    seed: int
    steps: int
    weighted_loss: float
    branch_weight_mass: Mapping[str, float]
    fit_branch_sources: tuple[str, ...] = ()
    scope_tag: str = SCOPE_TAG
    submission_clearance: str = SUBMISSION_CLEARANCE

    @property
    def parameter_count(self) -> int:
        if self.model_id in {"R10-S01", "R10-S00_cap"}:
            return S_DOMAIN_PARAMETER_COUNT
        return AFFINE_PARAMETER_COUNT


@dataclass(frozen=True)
class LengthQuartileAssignment:
    """Train-only code-point cutpoints and the resulting 1-based bins."""

    cutpoints: tuple[float, float, float]
    bins: np.ndarray


def _array_copy(values: Any) -> np.ndarray:
    result = np.ascontiguousarray(np.asarray(values, dtype=np.float64)).copy()
    result.setflags(write=False)
    return result


def _normalize_source(value: Any) -> str:
    source = str(value).casefold()
    if source == "official":
        return "official"
    if source in {"p1", "p2", "external", "combined_external"}:
        return "external"
    raise ValueError("Track S source is outside Official/P1/P2")


def _labels_to_indices(labels: Sequence[Any]) -> np.ndarray:
    values = np.asarray([str(value) for value in labels], dtype=object)
    unknown = set(values).difference(_LABEL_INDEX)
    if unknown:
        raise ValueError("Track S labels do not match the frozen canonical axis")
    return np.asarray([_LABEL_INDEX[value] for value in values], dtype=np.int64)


def _validate_z(z: Any, n_rows: int | None = None) -> np.ndarray:
    values = np.asarray(z, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != Z_WIDTH:
        raise ValueError("Track S requires an (N, 296) frozen carrier")
    if n_rows is not None and values.shape[0] != n_rows:
        raise ValueError("Track S arrays have inconsistent row counts")
    if not np.isfinite(values).all():
        raise ValueError("Track S carrier must be finite")
    return values


def _validate_probabilities(probabilities: Any, n_rows: int | None = None) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_CLASSES:
        raise ValueError("Track S probabilities must have shape (N, 18)")
    if n_rows is not None and values.shape[0] != n_rows:
        raise ValueError("Track S probability row count is inconsistent")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Track S probabilities must be finite and nonnegative")
    row_sums = values.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-10, rtol=0.0):
        raise ValueError("Track S probability rows must sum to one")
    return values


def parameter_count(model_or_arm: TrackSModel | str) -> int:
    """Return the trainable parameter count frozen for a Track S arm."""
    if isinstance(model_or_arm, TrackSModel):
        return model_or_arm.parameter_count
    arm = str(model_or_arm)
    if arm in {"R10-S01", "R10-S00_cap", "S01", "S00_cap"}:
        return S_DOMAIN_PARAMETER_COUNT
    if arm in {"R10-S00", "R10-S02", "R10-S02_full", "S00", "S02", "S02_full"}:
        return AFFINE_PARAMETER_COUNT
    raise ValueError("Unknown registered Track S arm")


def make_affine_features(z: Any) -> np.ndarray:
    """Append the affine offset to a frozen carrier without row interactions."""
    values = _validate_z(z)
    return np.concatenate([values, np.ones((len(values), 1), dtype=np.float64)], axis=1)


def _permuted_source_assignment(
    labels: np.ndarray,
    actual_sources: np.ndarray,
    ids: np.ndarray,
    *,
    fit_code: int,
) -> np.ndarray:
    shuffled = actual_sources.copy()
    generator = np.random.Generator(np.random.PCG64(BASE_SEED + int(fit_code)))
    for class_index, label in enumerate(contracts.CANONICAL_LABELS):
        rows = np.flatnonzero(labels == class_index)
        if len(rows) < 2:
            continue
        ordered = rows[np.argsort(ids[rows], kind="stable")]
        shuffled[ordered] = generator.permutation(actual_sources[ordered])
    return shuffled


def _model_output_name(arm: str) -> str:
    aliases = {
        "S00": "R10-S00",
        "S00_cap": "R10-S00_cap",
        "S01": "R10-S01",
        "S02": "R10-S02",
        "S02_full": "R10-S02_full",
    }
    if arm in aliases:
        return aliases[arm]
    if arm in aliases.values():
        return arm
    raise ValueError("Unknown registered Track S arm")


def fit_track_s_arm(
    z: Any,
    labels: Sequence[Any],
    source_groups: Sequence[Any],
    ids: Sequence[Any],
    arm: str,
    *,
    fit_code: int = 0,
    seed: int = BASE_SEED,
    steps: int = DEFAULT_STEPS,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    carrier_fit_ids: Sequence[Any] | None = None,
) -> TrackSModel:
    """Fit one registered affine S arm using the frozen full-batch Adam recipe.

    S01 and S00_cap use three affine matrices. The sham control permutes source
    assignments within each class in stable ID order, while D2 row weights
    always use the true sources. All validation inference uses the official
    residual branch through :func:`predict_track_s`.
    """
    output_name = _model_output_name(str(arm))
    values = _validate_z(z)
    label_values = np.asarray([str(value) for value in labels], dtype=object)
    source_values = np.asarray([_normalize_source(value) for value in source_groups], dtype=object)
    id_values = np.asarray([str(value) for value in ids], dtype=object)
    if any(array.ndim != 1 or len(array) != len(values) for array in (label_values, source_values, id_values)):
        raise ValueError("Track S fit metadata must be aligned vectors")
    if len(set(id_values.tolist())) != len(id_values):
        raise ValueError("Track S fit IDs must be unique")
    class_values = _labels_to_indices(label_values)
    if not 1 <= int(steps) <= DEFAULT_STEPS:
        raise ValueError("Track S uses one through one hundred full-batch updates")
    if float(learning_rate) <= 0 or not np.isfinite(float(learning_rate)):
        raise ValueError("Track S learning rate must be finite and positive")

    if output_name in {"R10-S02", "R10-S02_full"}:
        selected = source_values == "official"
        if not selected.any():
            raise ValueError("Official-only Track S head has no rows")
        values = values[selected]
        label_values = label_values[selected]
        class_values = class_values[selected]
        source_values = source_values[selected]
        id_values = id_values[selected]
    if set(class_values.tolist()) != set(range(N_CLASSES)):
        raise ValueError("Every Track S fit must contain all 18 classes")

    source_order = np.where(source_values == "official", 0, 1)
    order = np.lexsort((id_values, source_order))
    values = values[order]
    label_values = label_values[order]
    class_values = class_values[order]
    source_values = source_values[order]
    id_values = id_values[order]
    fit_id_tuple = tuple(id_values.tolist())
    if carrier_fit_ids is None:
        carrier_ids_tuple: tuple[str, ...] = ()
    else:
        carrier_ids_tuple = tuple(str(value) for value in carrier_fit_ids)
        if len(set(carrier_ids_tuple)) != len(carrier_ids_tuple):
            raise ValueError("Carrier fit IDs must be unique")
        if output_name in {"R10-S02", "R10-S02_full"} and not set(fit_id_tuple).issubset(set(carrier_ids_tuple)):
            raise ValueError("Head fit IDs must be a subset of carrier fit IDs")

    true_d2_weights = np.array(
        contracts.compute_d2_class_weights(label_values, source_values), dtype=np.float64, copy=True
    )
    if output_name in {"R10-S02", "R10-S02_full"}:
        row_weights = np.zeros(len(class_values), dtype=np.float64)
        for class_index in range(N_CLASSES):
            mask = class_values == class_index
            row_weights[mask] = (1.0 / N_CLASSES) / int(mask.sum())
    else:
        row_weights = true_d2_weights

    uses_private = output_name in {"R10-S01", "R10-S00_cap"}
    branch_sources = source_values.copy()
    if output_name == "R10-S00_cap":
        branch_sources = _permuted_source_assignment(
            class_values, source_values, id_values, fit_code=fit_code
        )

    # Import torch only for fitting; importing this module has no fitting side effects.
    import torch

    contracts.configure_cpu_threads(16)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + 10 * int(fit_code))
    augmented = make_affine_features(values)
    x_tensor = torch.as_tensor(augmented, dtype=torch.float64)
    y_tensor = torch.as_tensor(class_values, dtype=torch.long)
    weight_tensor = torch.as_tensor(row_weights, dtype=torch.float64)
    shared_initial = torch.empty((N_CLASSES, AFFINE_WIDTH), dtype=torch.float64)
    torch.nn.init.xavier_uniform_(shared_initial, generator=generator)
    shared = torch.nn.Parameter(shared_initial)
    parameters = [shared]
    official_private: torch.nn.Parameter | None = None
    external_private: torch.nn.Parameter | None = None
    if uses_private:
        official_private = torch.nn.Parameter(torch.zeros_like(shared_initial))
        external_private = torch.nn.Parameter(torch.zeros_like(shared_initial))
        parameters.extend([official_private, external_private])
    optimizer = torch.optim.Adam(
        parameters,
        lr=float(learning_rate),
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
    )
    official_mask = torch.as_tensor(branch_sources == "official", dtype=torch.float64).unsqueeze(1)
    external_mask = 1.0 - official_mask
    final_loss = float("nan")
    for _step in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        logits = x_tensor @ shared.T
        if uses_private:
            assert official_private is not None and external_private is not None
            logits = logits + official_mask * (x_tensor @ official_private.T)
            logits = logits + external_mask * (x_tensor @ external_private.T)
        cross_entropy = -(weight_tensor * torch.log_softmax(logits, dim=1).gather(1, y_tensor[:, None]).squeeze(1)).sum()
        regularizer = 0.005 / 2.0 * shared[:, :-1].square().sum()
        if uses_private:
            assert official_private is not None and external_private is not None
            regularizer = regularizer + 0.05 / 2.0 * (
                official_private.square().sum() + external_private.square().sum()
            )
        loss = cross_entropy + regularizer
        loss.backward()
        optimizer.step()
        final_loss = float(loss.detach().cpu())

    shared_array = shared.detach().cpu().numpy()
    official_array = (
        official_private.detach().cpu().numpy() if official_private is not None else np.zeros_like(shared_array)
    )
    external_array = (
        external_private.detach().cpu().numpy() if external_private is not None else np.zeros_like(shared_array)
    )
    branch_mass = {
        "official": float(row_weights[branch_sources == "official"].sum()),
        "external": float(row_weights[branch_sources != "official"].sum()),
    }
    return TrackSModel(
        model_id=output_name,
        shared_affine=_array_copy(shared_array),
        official_private_affine=_array_copy(official_array),
        external_private_affine=_array_copy(external_array),
        fit_ids=fit_id_tuple,
        carrier_fit_ids=carrier_ids_tuple,
        fit_code=int(fit_code),
        seed=int(seed),
        steps=int(steps),
        weighted_loss=final_loss,
        branch_weight_mass=branch_mass,
        fit_branch_sources=tuple(str(value) for value in branch_sources),
    )


def fit_outer_track_s_arm(
    z: Any,
    training_rows: pd.DataFrame,
    heldout_fold: int,
    arm: str,
    *,
    seed: int = BASE_SEED,
    steps: int = DEFAULT_STEPS,
) -> TrackSModel:
    """Select D2 rows for one outer fit, rejecting held-out Official IDs."""
    required = {"id", "label", "source_group", "fold"}
    if not required.issubset(training_rows.columns):
        raise ValueError("Track S outer rows lack required fit identity fields")
    sources = training_rows["source_group"].astype(str).str.casefold()
    official_allowed = sources.eq("official") & training_rows["fold"].astype(int).ne(int(heldout_fold))
    external_allowed = sources.isin(["p1", "p2"])
    selected = official_allowed | external_allowed
    frame = training_rows.loc[selected].reset_index(drop=True)
    # Select against the original mask to preserve exact carrier row alignment.
    row_positions = np.flatnonzero(selected.to_numpy())
    values = _validate_z(z, len(training_rows))[row_positions]
    if (frame.loc[frame["source_group"].astype(str).str.casefold().eq("official"), "fold"].astype(int) == int(heldout_fold)).any():
        raise ValueError("Held-out Official IDs reached a Track S outer head")
    return fit_track_s_arm(
        values,
        frame["label"].tolist(),
        frame["source_group"].tolist(),
        frame["id"].tolist(),
        arm,
        fit_code=int(heldout_fold),
        seed=seed,
        steps=steps,
    )


def predict_track_s(
    model: TrackSModel,
    z: Any,
    *,
    source_indicator: Sequence[Any] | None = None,
) -> np.ndarray:
    """Predict independently per passage with the fixed official branch.

    ``source_indicator`` is accepted only to make the inference boundary
    testable; it is intentionally never inspected or used.
    """
    del source_indicator
    values = _validate_z(z)
    augmented = make_affine_features(values)
    logits = augmented @ (model.shared_affine + model.official_private_affine).T
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probabilities = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return probabilities


def predict_track_s_training(
    model: TrackSModel,
    z: Any,
    source_groups: Sequence[Any],
    *,
    ids: Sequence[Any] | None = None,
) -> np.ndarray:
    """Route training rows by their known source for source-error diagnostics.

    This helper is for fit-set diagnostics only. Validation and test inference
    must call :func:`predict_track_s`, which always uses the fixed Official
    branch and does not accept a source feature.
    """
    values = _validate_z(z)
    sources = np.asarray([_normalize_source(value) for value in source_groups], dtype=object)
    if sources.ndim != 1 or len(sources) != len(values):
        raise ValueError("Training source assignments must align with carrier rows")
    branch_sources = sources
    if model.model_id == "R10-S00_cap":
        if ids is None:
            raise ValueError("S00_cap train diagnostics require IDs to recover its sham branch assignment")
        row_ids = np.asarray([str(value) for value in ids], dtype=object)
        if row_ids.ndim != 1 or len(row_ids) != len(values) or len(set(row_ids.tolist())) != len(row_ids):
            raise ValueError("S00_cap diagnostic IDs must be unique and align with carrier rows")
        if len(model.fit_branch_sources) != len(model.fit_ids):
            raise ValueError("S00_cap model is missing its fitted sham branch assignments")
        source_by_id = dict(zip(model.fit_ids, model.fit_branch_sources, strict=True))
        if not set(row_ids.tolist()).issubset(source_by_id):
            raise ValueError("S00_cap diagnostic rows are outside the head fit IDs")
        branch_sources = np.asarray([source_by_id[row_id] for row_id in row_ids], dtype=object)
    augmented = make_affine_features(values)
    shared_logits = augmented @ model.shared_affine.T
    official_logits = shared_logits + augmented @ model.official_private_affine.T
    external_logits = shared_logits + augmented @ model.external_private_affine.T
    logits = np.where(branch_sources[:, None] == "official", official_logits, external_logits)
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def predict_s03(probabilities: Any, length_bins: Sequence[int]) -> np.ndarray:
    """Apply registered Q1-only bounded softening without fitting a threshold."""
    values = _validate_probabilities(probabilities)
    bins = np.asarray(length_bins, dtype=np.int64)
    if bins.ndim != 1 or len(bins) != len(values) or ((bins < 1) | (bins > 4)).any():
        raise ValueError("R10-S03 needs one 1-based length quartile per row")
    output = values.copy()
    q1 = bins == 1
    if q1.any():
        logits = np.log(np.maximum(values[q1], 1e-300)) * 0.9
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        output[q1] = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return output


def canonical_oof_frame(
    ids: Sequence[Any],
    prompt_ids: Sequence[Any],
    folds: Sequence[int],
    model: str,
    probabilities: Any,
) -> pd.DataFrame:
    """Build a canonical R10 OOF frame with both numeric probability axes."""
    row_ids = np.asarray([str(value) for value in ids], dtype=object)
    prompts = np.asarray([str(value) for value in prompt_ids], dtype=object)
    fold_values = np.asarray(folds, dtype=np.int64)
    probs = _validate_probabilities(probabilities, len(row_ids))
    if prompts.ndim != 1 or len(prompts) != len(row_ids) or fold_values.ndim != 1 or len(fold_values) != len(row_ids):
        raise ValueError("Canonical OOF identity fields must be aligned")
    if len(set(row_ids.tolist())) != len(row_ids):
        raise ValueError("Canonical OOF IDs must be unique")
    if not np.isfinite(probs).all():
        raise ValueError("Canonical OOF probabilities must be finite")
    frame = pd.DataFrame({"id": row_ids, "prompt_id": prompts, "fold": fold_values, "model": str(model)})
    for index, column in enumerate(PROBABILITY_COLUMNS):
        frame[column] = probs[:, index]
    for index, column in enumerate(LABEL_PROBABILITY_COLUMNS):
        frame[column] = probs[:, index]
    frame["scope_tag"] = SCOPE_TAG
    frame["submission_clearance"] = SUBMISSION_CLEARANCE
    return frame


def effective_prompt_count(prompt_ids: Sequence[Any]) -> float:
    """Kish effective count from row frequencies of independent prompts."""
    values = np.asarray([str(value) for value in prompt_ids], dtype=object)
    if values.ndim != 1 or len(values) == 0:
        return 0.0
    _, counts = np.unique(values, return_counts=True)
    shares = counts.astype(np.float64) / float(counts.sum())
    return float(1.0 / np.square(shares).sum())


def compute_source_diagnostics(
    z: Any,
    labels: Sequence[Any],
    source_groups: Sequence[Any],
    prompt_ids: Sequence[Any],
    model: TrackSModel,
    *,
    ids: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Summarize train-only source support, feature moments and in-sample error."""
    values = _validate_z(z)
    label_values = np.asarray([str(value) for value in labels], dtype=object)
    sources = np.asarray([_normalize_source(value) for value in source_groups], dtype=object)
    prompts = np.asarray([str(value) for value in prompt_ids], dtype=object)
    probs = _validate_probabilities(
        predict_track_s_training(model, values, sources, ids=ids), len(values)
    )
    if any(item.ndim != 1 or len(item) != len(values) for item in (label_values, sources, prompts)):
        raise ValueError("Track S source diagnostic vectors must align")
    class_values = _labels_to_indices(label_values)
    predicted = np.argmax(probs, axis=1)

    support_rows: list[dict[str, Any]] = []
    for source in ("official", "external"):
        for class_index, label in enumerate(contracts.CANONICAL_LABELS):
            selected = (sources == source) & (class_values == class_index)
            prompt_slice = prompts[selected]
            support_rows.append(
                {
                    "source": source,
                    "label": label,
                    "rows": int(selected.sum()),
                    "prompts": int(np.unique(prompt_slice).size),
                    "effective_prompt_count": effective_prompt_count(prompt_slice),
                }
            )
    source_rows: list[dict[str, Any]] = []
    means: dict[str, np.ndarray] = {}
    covariances: dict[str, np.ndarray] = {}
    for source in ("official", "external"):
        selected = sources == source
        subset = values[selected]
        if len(subset):
            means[source] = subset.mean(axis=0)
            covariances[source] = np.cov(subset, rowvar=False, ddof=0) if len(subset) > 1 else np.zeros((Z_WIDTH, Z_WIDTH))
        source_rows.append(
            {
                "source": source,
                "rows": int(selected.sum()),
                "prompts": int(np.unique(prompts[selected]).size),
                "effective_prompt_count": effective_prompt_count(prompts[selected]),
                "train_error": float(np.mean(predicted[selected] != class_values[selected])) if selected.any() else None,
                "train_hits": int(np.sum(predicted[selected] == class_values[selected])) if selected.any() else 0,
            }
        )
    if set(means) == {"official", "external"}:
        mean_delta = means["official"] - means["external"]
        covariance_delta = covariances["official"] - covariances["external"]
        distance = {
            "official_rows": int((sources == "official").sum()),
            "external_rows": int((sources == "external").sum()),
            "mean_euclidean_distance": float(np.linalg.norm(mean_delta)),
            "covariance_frobenius_distance": float(np.linalg.norm(covariance_delta, ord="fro")),
            "moment_discrepancy": float(
                np.sqrt(np.dot(mean_delta, mean_delta) + np.square(covariance_delta).sum() / Z_WIDTH)
            ),
            "fit_scope": "training_rows_only",
        }
    else:
        distance = {
            "official_rows": int((sources == "official").sum()),
            "external_rows": int((sources == "external").sum()),
            "mean_euclidean_distance": None,
            "covariance_frobenius_distance": None,
            "moment_discrepancy": None,
            "fit_scope": "training_rows_only",
        }
    return {
        "source_class_support": pd.DataFrame(support_rows),
        "source_summary": pd.DataFrame(source_rows),
        "source_feature_distance": distance,
        "interpretation": "Descriptive train-only diagnostics; a source classifier score alone is not a balanced-accuracy result.",
    }


def _as_codepoint_lengths(values: Sequence[Any]) -> np.ndarray:
    result: list[int] = []
    for value in values:
        if isinstance(value, (int, np.integer)):
            length = int(value)
        elif isinstance(value, str):
            length = len(value)
        else:
            raise ValueError("Length inputs must be code-point counts or strings")
        if length < 0:
            raise ValueError("Code-point lengths cannot be negative")
        result.append(length)
    return np.asarray(result, dtype=np.int64)


def fit_length_quartiles(train_official_lengths: Sequence[Any]) -> np.ndarray:
    """Fit 25/50/75 code-point cutpoints on Official training rows only."""
    values = _as_codepoint_lengths(train_official_lengths)
    if len(values) == 0:
        raise ValueError("Length quartiles require Official training lengths")
    cutpoints = np.quantile(values.astype(np.float64), [0.25, 0.5, 0.75], method="linear")
    if not np.isfinite(cutpoints).all():
        raise FloatingPointError("Length quartile cutpoints are nonfinite")
    return np.asarray(cutpoints, dtype=np.float64)


def assign_length_quartiles(lengths: Sequence[Any], cutpoints: Sequence[float]) -> np.ndarray:
    """Assign Q1..Q4 with exact cutpoint ties retained in the lower bin."""
    values = _as_codepoint_lengths(lengths)
    cuts = np.asarray(cutpoints, dtype=np.float64)
    if cuts.shape != (3,) or not np.isfinite(cuts).all() or np.any(np.diff(cuts) < 0):
        raise ValueError("Length cutpoints must be three finite ordered values")
    return (np.searchsorted(cuts, values, side="left") + 1).astype(np.int8)


def fit_assign_length_quartiles(
    train_official_lengths: Sequence[Any], heldout_lengths: Sequence[Any]
) -> LengthQuartileAssignment:
    cuts = fit_length_quartiles(train_official_lengths)
    bins = assign_length_quartiles(heldout_lengths, cuts)
    frozen_bins = np.asarray(bins, dtype=np.int8).copy()
    frozen_bins.setflags(write=False)
    return LengthQuartileAssignment(tuple(float(value) for value in cuts), frozen_bins)


def fit_outer_length_quartiles(
    training_rows: pd.DataFrame,
    heldout_rows: pd.DataFrame,
    heldout_fold: int,
    *,
    length_column: str = "codepoint_length",
) -> LengthQuartileAssignment:
    """Build cutpoints from only non-held-out Official rows in the outer fit.

    ``length_column`` may hold integer code-point lengths or text values. Any
    external row in ``training_rows`` is ignored for the cutpoint fit.
    """
    required_train = {"source_group", "fold", length_column}
    required_heldout = {"source_group", length_column}
    if not required_train.issubset(training_rows.columns) or not required_heldout.issubset(heldout_rows.columns):
        raise ValueError("Outer length diagnostics lack fold, source or length fields")
    official_train = training_rows.loc[
        training_rows["source_group"].astype(str).str.casefold().eq("official")
        & training_rows["fold"].astype(int).ne(int(heldout_fold)),
        length_column,
    ]
    heldout_official = heldout_rows.loc[
        heldout_rows["source_group"].astype(str).str.casefold().eq("official"), length_column
    ]
    if not len(heldout_official):
        raise ValueError("Outer length diagnostics require Official held-out rows")
    return fit_assign_length_quartiles(official_train.tolist(), heldout_official.tolist())


def _slice_metrics(
    selected: np.ndarray,
    class_values: np.ndarray,
    prompt_ids: np.ndarray,
    probabilities: np.ndarray,
    reference_predictions: np.ndarray | None,
    minimum_prompts: int,
) -> dict[str, Any]:
    count = int(selected.sum())
    prompt_values = prompt_ids[selected]
    unique_prompts = int(np.unique(prompt_values).size)
    effective = effective_prompt_count(prompt_values)
    record: dict[str, Any] = {
        "n": count,
        "prompt_count": unique_prompts,
        "effective_prompt_count": effective,
        "empty_bin": count == 0,
        "small_bin": 0 < unique_prompts < int(minimum_prompts),
        "bin_status": "empty" if count == 0 else "small" if unique_prompts < int(minimum_prompts) else "ok",
        "hits": None,
        "balanced_accuracy": None,
        "top2_margin_mean": None,
        "rescues": None,
        "losses": None,
    }
    if count == 0:
        return record
    prediction = np.argmax(probabilities[selected], axis=1)
    truth = class_values[selected]
    correct = prediction == truth
    present = np.unique(truth)
    recalls = [float(np.mean(prediction[truth == cls] == cls)) for cls in present]
    top_two = np.partition(probabilities[selected], -2, axis=1)[:, -2:]
    margins = top_two.max(axis=1) - top_two.min(axis=1)
    record.update(
        {
            "hits": int(correct.sum()),
            "balanced_accuracy": float(np.mean(recalls)),
            "top2_margin_mean": float(margins.mean()),
        }
    )
    if reference_predictions is not None:
        reference_correct = reference_predictions[selected] == truth
        record["rescues"] = int(np.sum(~reference_correct & correct))
        record["losses"] = int(np.sum(reference_correct & ~correct))
    return record


def compute_length_slice_diagnostics(
    train_official_lengths: Sequence[Any],
    heldout_lengths: Sequence[Any],
    labels: Sequence[Any],
    probabilities: Any,
    prompt_ids: Sequence[Any],
    *,
    reference_probabilities: Any | None = None,
    fold: int | None = None,
    minimum_prompts: int = 3,
) -> pd.DataFrame:
    """Compute fold-local quartile, group-by-quartile and class-by-quartile metrics.

    Inputs may contain raw strings so their Unicode code-point lengths can be
    counted, but strings are never copied to the returned frame.
    """
    if int(minimum_prompts) < 1:
        raise ValueError("Small-bin prompt threshold must be positive")
    assignment = fit_assign_length_quartiles(train_official_lengths, heldout_lengths)
    class_values = _labels_to_indices(labels)
    probs = _validate_probabilities(probabilities, len(class_values))
    if len(assignment.bins) != len(class_values):
        raise ValueError("Length values and held-out labels must align")
    prompts = np.asarray([str(value) for value in prompt_ids], dtype=object)
    if prompts.ndim != 1 or len(prompts) != len(class_values):
        raise ValueError("Length diagnostic prompt IDs must align with held-out rows")
    reference_predictions: np.ndarray | None = None
    if reference_probabilities is not None:
        reference = _validate_probabilities(reference_probabilities, len(class_values))
        reference_predictions = np.argmax(reference, axis=1)
    records: list[dict[str, Any]] = []
    slices: list[tuple[str, str, np.ndarray]] = []
    for quartile in range(1, 5):
        qmask = assignment.bins == quartile
        slices.append(("quartile", f"Q{quartile}", qmask))
        for group in contracts.GROUP_INDICES:
            group_indices = np.asarray(contracts.GROUP_INDICES[group], dtype=np.int64)
            slices.append(("group_quartile", f"Q{quartile}|{group}", qmask & np.isin(class_values, group_indices)))
        for class_index, label in enumerate(contracts.CANONICAL_LABELS):
            slices.append(("class_quartile", f"Q{quartile}|{label}", qmask & (class_values == class_index)))
    for slice_type, slice_name, selected in slices:
        metrics = _slice_metrics(
            selected,
            class_values,
            prompts,
            probs,
            reference_predictions,
            int(minimum_prompts),
        )
        records.append(
            {
                "fold": None if fold is None else int(fold),
                "slice_type": slice_type,
                "slice": slice_name,
                "q25": assignment.cutpoints[0],
                "q50": assignment.cutpoints[1],
                "q75": assignment.cutpoints[2],
                **metrics,
                "scope_tag": SCOPE_TAG,
                "submission_clearance": SUBMISSION_CLEARANCE,
            }
        )
    return pd.DataFrame.from_records(records)


def _sequence_digest(values: Sequence[Any]) -> str:
    payload = "\n".join(str(value) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def fit_s02_full(
    cache: Mapping[str, Any],
    reference_data: Mapping[str, pd.DataFrame],
    *,
    heldout_fold: int,
    seed: int = BASE_SEED,
    steps: int = DEFAULT_STEPS,
) -> tuple[TrackSModel, Any]:
    """Refit the carrier and head strictly on outer-training Official rows.

    The contracts helper constructs its carrier fit slice with ``official_only``
    enabled. This wrapper independently verifies both fit ID sets before the
    resulting carrier rows reach the official-only head.
    """
    if "dev" not in reference_data or "row_index_identity" not in cache or "arrays" not in cache:
        raise ValueError("S02_full requires verified cache identity, arrays and Dev metadata")
    dev = reference_data["dev"]
    required = {"id", "label", "prompt_id", "prompt_key", "source_group", "fold"}
    if not required.issubset(dev.columns):
        raise ValueError("S02_full Dev metadata is incomplete")
    official = dev.loc[
        dev["source_group"].astype(str).str.casefold().eq("official")
        & dev["fold"].astype(int).ne(int(heldout_fold))
    ].copy()
    official = official.sort_values("id", key=lambda series: series.astype(str), kind="stable").reset_index(drop=True)
    expected_ids = tuple(official["id"].astype(str).tolist())
    if not expected_ids or official["id"].astype(str).duplicated().any():
        raise ValueError("S02_full official fit IDs must be nonempty and unique")

    carrier, _carrier_hash = contracts.fit_fold_safe_carrier(
        cache,
        reference_data,
        scope="outer",
        exclusion_folds=(int(heldout_fold),),
        official_only=True,
    )
    if carrier.fit_id_sha256 != _sequence_digest(expected_ids):
        raise ValueError("S02_full carrier fit IDs do not equal the permitted Official training IDs")

    identity = cache["row_index_identity"]
    if not isinstance(identity, pd.DataFrame) or not {"id", "source_group"}.issubset(identity.columns):
        raise ValueError("S02_full cache identity is incomplete")
    identity_sources = identity["source_group"].astype(str).str.casefold()
    selected_positions = np.flatnonzero(
        identity["id"].astype(str).isin(set(expected_ids)).to_numpy()
        & identity_sources.eq("official").to_numpy()
    )
    selected_ids = tuple(identity.iloc[selected_positions]["id"].astype(str).tolist())
    if set(selected_ids) != set(expected_ids) or len(selected_ids) != len(expected_ids):
        raise ValueError("S02_full carrier transform slice does not match official fit IDs")
    feature_slice = {
        name: np.asarray(array)[selected_positions]
        for name, array in cache["arrays"].items()
    }
    z = carrier.transform(feature_slice)
    indexed = official.set_index(official["id"].astype(str), drop=False)
    ordered = indexed.loc[list(selected_ids)].reset_index(drop=True)
    if not np.array_equal(ordered["id"].astype(str).to_numpy(), np.asarray(selected_ids, dtype=object)):
        raise ValueError("S02_full transformed rows and head labels have different order")
    model = fit_track_s_arm(
        z,
        ordered["label"].tolist(),
        ordered["source_group"].tolist(),
        selected_ids,
        "R10-S02_full",
        fit_code=int(heldout_fold),
        seed=seed,
        steps=steps,
        carrier_fit_ids=expected_ids,
    )
    if model.fit_ids != selected_ids or model.carrier_fit_ids != expected_ids:
        raise AssertionError("S02_full head and carrier fit identity audit failed")
    return model, carrier


__all__ = [
    "AFFINE_PARAMETER_COUNT",
    "BASE_SEED",
    "DEFAULT_STEPS",
    "LengthQuartileAssignment",
    "PROBABILITY_COLUMNS",
    "SCOPE_TAG",
    "S_DOMAIN_PARAMETER_COUNT",
    "SUBMISSION_CLEARANCE",
    "TrackSModel",
    "assign_length_quartiles",
    "canonical_oof_frame",
    "compute_length_slice_diagnostics",
    "compute_source_diagnostics",
    "effective_prompt_count",
    "fit_assign_length_quartiles",
    "fit_length_quartiles",
    "fit_outer_length_quartiles",
    "fit_outer_track_s_arm",
    "fit_s02_full",
    "fit_track_s_arm",
    "make_affine_features",
    "parameter_count",
    "predict_s03",
    "predict_track_s",
    "predict_track_s_training",
]
