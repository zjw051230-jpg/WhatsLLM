"""NTL-R10 Track F: deduplicated anchors and fresh nested calibration.

This module accepts archived anchor probabilities only through the verified
contract replay record. Fresh panel models are injected through a deliberately
split ``fit`` / ``predict`` interface: split fitting receives training rows
and labels, while held-out feature rows are supplied only after fitting.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Protocol, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from whatsllm.experiments.r10.contracts import (
    CANONICAL_LABELS,
    SCOPE_TAG,
    SUBMISSION_CLEARANCE,
    exclusion_code,
)


EPS = 1e-12
N_ROWS = 900
N_LABELS = 18
N_FOLDS = 5
ROWS_PER_FOLD = 180
INNER_ROWS_PER_OUTER = 720
EXTERNAL_FIT_COUNTS = {"p1": 2466, "p2": 767}
RHO = 0.05
A_BOUNDS = (0.5, 1.5)
B_BOUNDS = (0.0, 0.25)
PROJECTED_GRADIENT_MAX = 1e-7
VOTERS = (
    "fresh_R08_Row10_standalone",
    "fresh_R09-C02",
    "fresh_R10-H02_standalone",
)
ANCHOR_VOTERS = (VOTERS[0], VOTERS[2])
AUXILIARY_VOTER = VOTERS[1]
READOUT_FIXED = "F03_fixed_a1_b0"
READOUT_B0 = "F03_refit_b0"
READOUT_JOINT = "R10-F03_joint"
READOUTS = (READOUT_FIXED, READOUT_B0, READOUT_JOINT)
REGISTRY_READOUTS = {
    READOUT_FIXED: "R10-F03_fixed",
    READOUT_B0: "R10-F03_B0",
    READOUT_JOINT: "R10-F03",
}
FULL_B8_JOINT_STATUS = "FIXED_ONLY / UNAVAILABLE_NO_NESTED_B8"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FIT_NODE_TYPES = frozenset({"outer_fit", "inner_pair_fit"})
_PREDICTION_NODE_TYPES = frozenset(
    {"outer_prediction", "directed_inner_slice", "pooled_outer_prediction"}
)
_ALLOWED_NODE_TYPES = frozenset(
    {
        "carrier_fit",
        "outer_fit",
        "inner_pair_fit",
        "outer_prediction",
        "directed_inner_slice",
        "calibration_fit",
        "pooled_outer_prediction",
    }
)


class SplitFitter(Protocol):
    """Injected fresh-voter fitter with held-out geometry kept out of fit."""

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        *,
        row_ids: Sequence[str],
        prompt_ids: Sequence[str],
        context: Mapping[str, Any],
    ) -> "SplitFitArtifact": ...

    def predict(
        self,
        artifact: "SplitFitArtifact",
        target_features: np.ndarray,
        *,
        row_ids: Sequence[str],
        prompt_ids: Sequence[str],
        context: Mapping[str, Any],
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class SplitFitArtifact:
    """Fitter-attached model identities; model objects stay outside JSON."""

    model: Any
    model_sha256: str
    fitter_code_sha256: str
    config_sha256: str
    carrier_sha256: str | None = None
    seed_child_sha256: tuple[str, ...] = ()
    seed_child_seeds: tuple[int, ...] = ()
    fit_ids: tuple[str, ...] = ()
    external_fit_ids: tuple[str, ...] = ()
    external_fit_ids_by_source: Mapping[str, tuple[str, ...]] | None = None


@dataclass
class ProvenanceDAG:
    """JSON-safe provenance nodes with numeric payloads held separately."""

    nodes: list[dict[str, Any]]
    schema_version: int = 1

    def to_dict(self) -> dict[str, Any]:
        value = {"schema_version": int(self.schema_version), "nodes": self.nodes}
        _assert_json_native(value)
        return value

    def to_json(self) -> str:
        return json.dumps(
            self.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    @classmethod
    def from_json(cls, payload: str) -> "ProvenanceDAG":
        value = json.loads(payload)
        if not isinstance(value, dict) or set(value) != {"schema_version", "nodes"}:
            raise ValueError("Invalid Track F provenance JSON shape")
        if value["schema_version"] != 1 or not isinstance(value["nodes"], list):
            raise ValueError("Unsupported Track F provenance schema")
        _assert_json_native(value)
        return cls(nodes=value["nodes"], schema_version=1)


def _assert_json_native(value: Any, *, path: str = "metadata") -> None:
    if value is None or isinstance(value, (str, bool, int)):
        if isinstance(value, str) and (
            value.startswith(("/", "~/"))
            or re.search(r"(?:^|[/\\])(?:Users|home)[/\\]", value, re.IGNORECASE)
            or "\\" in value
        ):
            raise ValueError(f"Absolute or host-specific path in {path}")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Non-finite number in {path}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _assert_json_native(item, path=f"{path}[{index}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"Non-string JSON key in {path}")
            _assert_json_native(key, path=f"{path}.key")
            _assert_json_native(item, path=f"{path}.{key}")
        return
    raise TypeError(f"Non-native JSON value at {path}: {type(value).__name__}")


def _as_native(value: Any) -> Any:
    """Copy fitter metadata into JSON-native containers, rejecting arrays."""
    if isinstance(value, dict):
        return {str(key): _as_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_native(item) for item in value]
    _assert_json_native(value)
    return value


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(value: Any) -> str:
    native = _as_native(value)
    encoded = json.dumps(
        native, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _calibration_solver_config() -> dict[str, Any]:
    return {
        "solver": "L-BFGS-B",
        "start": [1.0, 0.0],
        "A_bounds": [0.5, 1.5],
        "B_bounds": [0.0, 0.25],
        "rho": RHO,
        "maxiter": 500,
        "ftol": 1e-14,
        "projected_gradient_max": PROJECTED_GRADIENT_MAX,
        "inner_rows": INNER_ROWS_PER_OUTER,
    }


def _calibration_fit_digest(
    *,
    outer_fold: int,
    readout: str,
    parent_ids: Sequence[str],
    target_ids: Sequence[str],
    prompt_digest: str,
    labels_digest: str,
    config_digest: str,
    fit_result: Mapping[str, Any],
) -> str:
    return _sha256_json(
        {
            "outer_fold": int(outer_fold),
            "readout": readout,
            "parent_ids": list(parent_ids),
            "target_ids": list(target_ids),
            "prompt_digest": prompt_digest,
            "labels_digest": labels_digest,
            "config_digest": config_digest,
            "fit_result": _as_native(dict(fit_result)),
        }
    )


def _array_sha256(values: np.ndarray, *, dtype: str) -> str:
    array = np.ascontiguousarray(np.asarray(values, dtype=dtype))
    hasher = hashlib.sha256()
    hasher.update(json.dumps(list(array.shape), separators=(",", ":")).encode("ascii"))
    hasher.update(array.tobytes(order="C"))
    return hasher.hexdigest()


def _logits_sha256(logits: np.ndarray) -> str:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_LABELS or not np.isfinite(values).all():
        raise ValueError("Prediction logits must be finite N×18 FP64 values")
    return _array_sha256(values, dtype="<f8")


def _normalize_leaf_probabilities(values: np.ndarray, *, name: str) -> np.ndarray:
    probs = np.asarray(values, dtype=np.float64)
    if probs.ndim != 2 or probs.shape[1] != N_LABELS:
        raise ValueError(f"{name} must be a two-dimensional 18-label matrix")
    if not np.isfinite(probs).all() or (probs < 0.0).any():
        raise ValueError(f"{name} contains invalid probabilities")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-8, rtol=0.0):
        raise ValueError(f"{name} rows must already be normalized probabilities")
    clipped = np.clip(probs, EPS, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    return np.exp(values - logsumexp(values, axis=1, keepdims=True))


def _log_pool(
    members: Sequence[np.ndarray], weights: Sequence[float] | None = None
) -> np.ndarray:
    if not members:
        raise ValueError("A log-pool needs at least one member")
    normalized = [_normalize_leaf_probabilities(item, name="pool member") for item in members]
    shape = normalized[0].shape
    if any(item.shape != shape for item in normalized):
        raise ValueError("Log-pool members are not aligned")
    if weights is None:
        weights = [1.0 / len(normalized)] * len(normalized)
    if len(weights) != len(normalized) or not np.isclose(sum(weights), 1.0, atol=1e-15):
        raise ValueError("Log-pool weights must align and sum to one")
    pooled_logits = sum(float(weight) * np.log(item) for item, weight in zip(normalized, weights))
    return _softmax(pooled_logits)


def _labels_to_indices(labels: Sequence[Any]) -> np.ndarray:
    lookup = {str(label): index for index, label in enumerate(CANONICAL_LABELS)}
    output = np.empty(len(labels), dtype=np.int64)
    for row, label in enumerate(labels):
        if isinstance(label, (int, np.integer)) and int(label) in range(N_LABELS):
            output[row] = int(label)
        else:
            try:
                output[row] = lookup[str(label)]
            except KeyError as exc:
                raise ValueError("Unknown canonical Track F label") from exc
    return output


def _metric(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int]:
    y = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    hits = int((np.argmax(probs, axis=1) == y).sum())
    nll = float(-np.log(np.maximum(probs[np.arange(len(y)), y], EPS)).mean())
    return {"exact_hits": hits, "mean_nll": nll, "rows": int(len(y))}


def _pairwise_rescue_loss(
    labels: np.ndarray, candidate: np.ndarray, reference: np.ndarray
) -> dict[str, int]:
    y = np.asarray(labels, dtype=np.int64)
    candidate_hit = np.argmax(candidate, axis=1) == y
    reference_hit = np.argmax(reference, axis=1) == y
    return {
        "candidate_rescues": int(np.count_nonzero(candidate_hit & ~reference_hit)),
        "candidate_losses": int(np.count_nonzero(~candidate_hit & reference_hit)),
        "candidate_hits": int(candidate_hit.sum()),
        "reference_hits": int(reference_hit.sum()),
    }


def build_deduplicated_anchor_pools(
    replay: Mapping[str, Any],
    *,
    labels: Sequence[Any],
    label_ids: Sequence[str],
) -> dict[str, Any]:
    """Construct the registered F01/F02 pools from verified archived replay."""
    if replay.get("status") != "R10_ARCHIVED_REPLAY_VERIFIED":
        raise ValueError("Track F requires the verified archived anchor replay")
    if replay.get("scope_tag") != SCOPE_TAG or replay.get("submission_clearance") != SUBMISSION_CLEARANCE:
        raise ValueError("Archived anchor replay scope labels are invalid")
    b8 = np.asarray(replay.get("b8_members"), dtype=np.float64)
    q_c = np.asarray(replay.get("q_C"), dtype=np.float64)
    q_n = np.asarray(replay.get("q_N"), dtype=np.float64)
    dev_ids = tuple(str(value) for value in replay.get("dev_ids", ()))
    if b8.shape != (8, N_ROWS, N_LABELS):
        raise ValueError("Verified B8 must contain eight aligned 900×18 members")
    if q_c.shape != (N_ROWS, N_LABELS) or q_n.shape != (N_ROWS, N_LABELS):
        raise ValueError("Verified q_C and q_N must each be 900×18")
    if len(dev_ids) != N_ROWS or len(set(dev_ids)) != N_ROWS:
        raise ValueError("Verified anchor replay IDs must be unique and complete")
    if tuple(str(value) for value in label_ids) != dev_ids:
        raise ValueError("Track F labels do not align with verified replay IDs")
    if len(labels) != N_ROWS:
        raise ValueError("Track F requires 900 aligned official Dev labels")
    y = _labels_to_indices(labels)

    members = [_normalize_leaf_probabilities(item, name="B8 member") for item in b8]
    c = _normalize_leaf_probabilities(q_c, name="q_C")
    n = _normalize_leaf_probabilities(q_n, name="q_N")
    log_b8 = sum(np.log(item) for item in members)
    f01 = _softmax((log_b8 + 0.5 * np.log(c) + 0.5 * np.log(n)) / 9.0)
    f02 = _softmax((log_b8 + np.log(c) + np.log(n)) / 10.0)
    c9 = _softmax((log_b8 + np.log(c)) / 9.0)
    row10_b8 = _softmax((log_b8 + np.log(n)) / 9.0)
    b8_only = _softmax(log_b8 / 8.0)

    c9_historical = _normalize_leaf_probabilities(c9, name="C9 intermediate")
    row10_historical = _normalize_leaf_probabilities(row10_b8, name="Row10+B8 intermediate")
    clipped_geometric = _softmax(
        0.5 * np.log(c9_historical) + 0.5 * np.log(row10_historical)
    )
    exact_geom_diff = float(np.max(np.abs(f01 - clipped_geometric)))
    if not exact_geom_diff < 1e-12:
        raise ValueError("F01 failed the clipped C9 / Row10+B8 geometric parity check")

    diagnostics: dict[str, Any] = {
        "F01_vs_clipped_geometric_C9_Row10_B8": {
            "max_abs_diff": exact_geom_diff,
            "tolerance_exclusive": 1e-12,
            "passed": True,
        },
        "F02_member_weights": [0.1] * 10,
        "oracle_union": {
            "label": "ORACLE_DIAGNOSTIC_ONLY",
            "models": ["R10-F01", "R10-F02", "C9", "Row10+B8", "B8"],
        },
    }
    comparison = {
        "R10-F02": f02,
        "C9": c9,
        "Row10+B8": row10_b8,
        "B8": b8_only,
    }
    diagnostics["pairwise_rescue_loss"] = {
        name: _pairwise_rescue_loss(y, f01, probability)
        for name, probability in comparison.items()
    }
    hit_matrix = [np.argmax(item, axis=1) == y for item in (f01, *comparison.values())]
    oracle_hits = int(np.logical_or.reduce(hit_matrix).sum())
    diagnostics["oracle_union"].update(
        {
            "exact_hits": oracle_hits,
            "rows": N_ROWS,
            "hit_rate": float(oracle_hits / N_ROWS),
        }
    )
    diagnostics["metrics"] = {
        name: _metric(y, probability)
        for name, probability in {
            "R10-F01": f01,
            "R10-F02": f02,
            **comparison,
        }.items()
    }
    for value in diagnostics.values():
        _assert_json_native(value)
    return {
        "F01": f01,
        "F02": f02,
        "C9": c9,
        "Row10_B8": row10_b8,
        "B8": b8_only,
        "F02_weights": tuple([0.1] * 10),
        "diagnostics": diagnostics,
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }


def equal_log_pool(members: Sequence[np.ndarray]) -> np.ndarray:
    """Equal-weight FP64 log pool used for the fresh N/H anchor."""
    return _log_pool(members)


def _objective_and_gradient(
    parameters: np.ndarray,
    x: np.ndarray,
    y_feature: np.ndarray,
    labels: np.ndarray,
    *,
    rho: float,
) -> tuple[float, np.ndarray]:
    a_value, b_value = (float(parameters[0]), float(parameters[1]))
    logits = a_value * x + b_value * y_feature
    normalizer = logsumexp(logits, axis=1)
    rows = np.arange(len(labels))
    nll = normalizer - logits[rows, labels]
    penalty = float(rho) * ((a_value - 1.0) ** 2 + b_value**2)
    probs = _softmax(logits)
    probs[rows, labels] -= 1.0
    gradient = np.asarray(
        [
            np.mean(np.sum(probs * x, axis=1)) + 2.0 * rho * (a_value - 1.0),
            np.mean(np.sum(probs * y_feature, axis=1)) + 2.0 * rho * b_value,
        ],
        dtype=np.float64,
    )
    return float(nll.mean() + penalty), gradient


def _projected_gradient_inf(
    parameters: Sequence[float], gradient: Sequence[float], bounds: Sequence[tuple[float, float]]
) -> float:
    x = np.asarray(parameters, dtype=np.float64)
    g = np.asarray(gradient, dtype=np.float64).copy()
    for index, (lower, upper) in enumerate(bounds):
        if x[index] <= lower + 1e-10 and g[index] > 0.0:
            g[index] = 0.0
        elif x[index] >= upper - 1e-10 and g[index] < 0.0:
            g[index] = 0.0
    return float(np.max(np.abs(g)))


def fit_joint_ab(
    anchor_probabilities: np.ndarray,
    auxiliary_probabilities: np.ndarray,
    labels: Sequence[Any],
    *,
    rho: float = RHO,
) -> dict[str, Any]:
    """Fit bounded FP64 (A,B) on the supplied, already double-excluded rows."""
    anchor = _normalize_leaf_probabilities(anchor_probabilities, name="joint anchor")
    auxiliary = _normalize_leaf_probabilities(auxiliary_probabilities, name="joint auxiliary")
    y = _labels_to_indices(labels)
    if (
        anchor.shape != auxiliary.shape
        or len(y) != len(anchor)
        or len(y) != INNER_ROWS_PER_OUTER
    ):
        raise ValueError("Joint calibration requires exactly 720 aligned double-excluded rows")
    if float(rho) != RHO:
        raise ValueError("Track F freezes rho at 0.05")
    x = np.log(anchor)
    y_feature = np.log(np.clip(auxiliary, EPS, 1.0))

    def evaluate(parameters: np.ndarray) -> tuple[float, np.ndarray]:
        return _objective_and_gradient(parameters, x, y_feature, y, rho=RHO)

    fitted = minimize(
        lambda parameters: evaluate(parameters),
        x0=np.asarray([1.0, 0.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=(A_BOUNDS, B_BOUNDS),
        options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-12, "maxls": 50},
    )
    objective, gradient = evaluate(np.asarray(fitted.x, dtype=np.float64))
    projected = _projected_gradient_inf(fitted.x, gradient, (A_BOUNDS, B_BOUNDS))
    if not fitted.success or projected > PROJECTED_GRADIENT_MAX:
        raise RuntimeError(
            f"Joint calibration did not converge: {fitted.message}; projected gradient={projected:.3g}"
        )
    a_value, b_value = (float(fitted.x[0]), float(fitted.x[1]))
    return {
        "A": a_value,
        "B": b_value,
        "rho": RHO,
        "objective": float(objective),
        "inner_mean_nll": float(objective - RHO * ((a_value - 1.0) ** 2 + b_value**2)),
        "penalty": float(RHO * ((a_value - 1.0) ** 2 + b_value**2)),
        "projected_gradient_inf": projected,
        "iterations": int(fitted.nit),
        "converged": bool(fitted.success),
        "at_A_lower": bool(abs(a_value - A_BOUNDS[0]) <= 1e-8),
        "at_A_upper": bool(abs(a_value - A_BOUNDS[1]) <= 1e-8),
        "at_B_lower": bool(abs(b_value - B_BOUNDS[0]) <= 1e-8),
        "at_B_upper": bool(abs(b_value - B_BOUNDS[1]) <= 1e-8),
    }


def fit_temperature_a(
    anchor_probabilities: np.ndarray,
    labels: Sequence[Any],
    *,
    rho: float = RHO,
) -> dict[str, Any]:
    """Fit the matched B=0 control with the same penalty and A bounds."""
    anchor = _normalize_leaf_probabilities(anchor_probabilities, name="temperature anchor")
    y = _labels_to_indices(labels)
    if len(anchor) != len(y) or len(y) != INNER_ROWS_PER_OUTER:
        raise ValueError("Temperature-only calibration requires exactly 720 double-excluded rows")
    if float(rho) != RHO:
        raise ValueError("Track F freezes rho at 0.05")
    x = np.log(anchor)

    def evaluate(parameter: np.ndarray) -> tuple[float, np.ndarray]:
        a_value = float(parameter[0])
        logits = a_value * x
        rows = np.arange(len(y))
        probs = _softmax(logits)
        nll = logsumexp(logits, axis=1) - logits[rows, y]
        probs[rows, y] -= 1.0
        penalty = RHO * (a_value - 1.0) ** 2
        gradient = np.asarray(
            [np.mean(np.sum(probs * x, axis=1)) + 2.0 * RHO * (a_value - 1.0)],
            dtype=np.float64,
        )
        return float(nll.mean() + penalty), gradient

    fitted = minimize(
        evaluate,
        x0=np.asarray([1.0], dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=(A_BOUNDS,),
        options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-12, "maxls": 50},
    )
    objective, gradient = evaluate(np.asarray(fitted.x, dtype=np.float64))
    projected = _projected_gradient_inf(fitted.x, gradient, (A_BOUNDS,))
    if not fitted.success or projected > PROJECTED_GRADIENT_MAX:
        raise RuntimeError(
            f"Temperature-only calibration did not converge: {fitted.message}; projected gradient={projected:.3g}"
        )
    a_value = float(fitted.x[0])
    return {
        "A": a_value,
        "B": 0.0,
        "rho": RHO,
        "objective": float(objective),
        "inner_mean_nll": float(objective - RHO * (a_value - 1.0) ** 2),
        "penalty": float(RHO * (a_value - 1.0) ** 2),
        "projected_gradient_inf": projected,
        "iterations": int(fitted.nit),
        "converged": bool(fitted.success),
        "at_A_lower": bool(abs(a_value - A_BOUNDS[0]) <= 1e-8),
        "at_A_upper": bool(abs(a_value - A_BOUNDS[1]) <= 1e-8),
        "at_B_lower": True,
        "at_B_upper": False,
    }


def calibrate_logits(
    anchor_probabilities: np.ndarray, auxiliary_probabilities: np.ndarray, A: float, B: float
) -> np.ndarray:
    anchor = _normalize_leaf_probabilities(anchor_probabilities, name="calibration anchor")
    auxiliary = _normalize_leaf_probabilities(auxiliary_probabilities, name="calibration auxiliary")
    if anchor.shape != auxiliary.shape:
        raise ValueError("Calibration voters are not aligned")
    if not A_BOUNDS[0] <= float(A) <= A_BOUNDS[1]:
        raise ValueError("A is outside the frozen Track F bounds")
    if not B_BOUNDS[0] <= float(B) <= B_BOUNDS[1]:
        raise ValueError("B is outside the frozen Track F bounds")
    return float(A) * np.log(anchor) + float(B) * np.log(np.clip(auxiliary, EPS, 1.0))


def canonical_oof_frame(
    *,
    row_ids: Sequence[str],
    prompt_ids: Sequence[str],
    folds: Sequence[int],
    model: str,
    probabilities: np.ndarray,
) -> pd.DataFrame:
    """Build the canonical R10 OOF column order for one Track F readout."""
    ids = [str(value) for value in row_ids]
    prompts = [str(value) for value in prompt_ids]
    fold_values = np.asarray(folds, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if len(ids) != len(prompts) or len(ids) != len(fold_values) or probs.shape != (len(ids), N_LABELS):
        raise ValueError("Canonical Track F OOF columns are not aligned")
    if len(set(ids)) != len(ids) or not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("Canonical Track F OOF values are invalid")
    normalized = probs / probs.sum(axis=1, keepdims=True)
    data: dict[str, Any] = {
        "id": ids,
        "prompt_id": prompts,
        "fold": fold_values,
        "model": [str(model)] * len(ids),
    }
    for index in range(N_LABELS):
        data[f"p_{index:02d}"] = normalized[:, index]
    for index, label in enumerate(CANONICAL_LABELS):
        data[f"prob_{label}"] = normalized[:, index]
    data["scope_tag"] = [SCOPE_TAG] * len(ids)
    data["submission_clearance"] = [SUBMISSION_CLEARANCE] * len(ids)
    frame = pd.DataFrame(data)
    expected = [
        "id",
        "prompt_id",
        "fold",
        "model",
        *(f"p_{index:02d}" for index in range(N_LABELS)),
        *(f"prob_{label}" for label in CANONICAL_LABELS),
        "scope_tag",
        "submission_clearance",
    ]
    return frame.loc[:, expected]


def _resolve_d2_lineage(
    fitter: SplitFitter,
    artifact: SplitFitArtifact,
    *,
    excluded_folds: tuple[int, ...],
    official_train_ids: Sequence[str],
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]]]:
    """Resolve the exact Official and P1/P2 IDs attached to this split fit."""
    provided_official = tuple(str(value) for value in artifact.fit_ids)
    provided_external = tuple(str(value) for value in artifact.external_fit_ids)
    provided_by_source = {
        str(source).casefold(): tuple(str(value) for value in values)
        for source, values in (artifact.external_fit_ids_by_source or {}).items()
    }

    expected_from_context: tuple[tuple[str, ...], tuple[str, ...], dict[str, tuple[str, ...]]] | None = None
    run_context = getattr(fitter, "context", None)
    fit_rows_method = getattr(run_context, "fit_rows", None)
    if callable(fit_rows_method):
        rows = fit_rows_method(excluded_folds)
        if not isinstance(rows, pd.DataFrame) or not {"id", "source_group"}.issubset(rows.columns):
            raise ValueError("Fitter RunContext returned incomplete D2 fit identities")
        ids = rows["id"].astype(str).tolist()
        sources = rows["source_group"].astype(str).str.casefold().tolist()
        if len(ids) != len(set(ids)) or any(source not in {"official", "p1", "p2"} for source in sources):
            raise ValueError("Fitter RunContext returned invalid D2 sources or duplicate IDs")
        official = tuple(row_id for row_id, source in zip(ids, sources) if source == "official")
        by_source = {
            source: tuple(row_id for row_id, actual in zip(ids, sources) if actual == source)
            for source in ("p1", "p2")
        }
        external = (*by_source["p1"], *by_source["p2"])
        expected_from_context = (official, external, by_source)

    if expected_from_context is not None:
        official_ids, external_ids, by_source_ids = expected_from_context
        if provided_official and provided_official != official_ids:
            raise ValueError("Fitter-attached Official IDs disagree with its verified RunContext")
        if provided_external and provided_external != external_ids:
            raise ValueError("Fitter-attached external IDs disagree with its verified RunContext")
        if provided_by_source and provided_by_source != by_source_ids:
            raise ValueError("Fitter-attached P1/P2 IDs disagree with its verified RunContext")
    else:
        if not provided_official or not provided_external or set(provided_by_source) != {"p1", "p2"}:
            raise ValueError("Split fitter must attach complete Official and P1/P2 D2 training IDs")
        official_ids, external_ids, by_source_ids = (
            provided_official,
            provided_external,
            provided_by_source,
        )

    train_ids = tuple(str(value) for value in official_train_ids)
    if official_ids != train_ids:
        raise ValueError("Full D2 Official fit IDs must equal the train-only Official rows")
    if len(official_ids) != len(set(official_ids)) or len(external_ids) != len(set(external_ids)):
        raise ValueError("D2 fit ID lists contain duplicates")
    if set(official_ids) & set(external_ids):
        raise ValueError("Official and external D2 fit IDs overlap")
    if set(by_source_ids) != {"p1", "p2"}:
        raise ValueError("External D2 fit IDs must be separated into P1 and P2")
    if any(len(by_source_ids[source]) != EXTERNAL_FIT_COUNTS[source] for source in EXTERNAL_FIT_COUNTS):
        raise ValueError("External D2 fit IDs do not match the frozen P1/P2 roster sizes")
    flattened_external = (*by_source_ids["p1"], *by_source_ids["p2"])
    if flattened_external != external_ids:
        raise ValueError("external_fit_ids do not equal the ordered P1/P2 ID union")
    return official_ids, external_ids, by_source_ids


def full_b8_joint_calibration_status() -> dict[str, str]:
    return {
        "status": FULL_B8_JOINT_STATUS,
        "reason": "Historical B8 has no verified double-excluded inner lineage",
    }


def _validate_panel_inputs(
    features_by_voter: Mapping[str, np.ndarray],
    labels: Sequence[Any],
    folds: Sequence[int],
    row_ids: Sequence[str],
    prompt_ids: Sequence[str],
    fitters: Mapping[str, SplitFitter],
    source_scope: str,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, tuple[str, ...], tuple[str, ...]]:
    if source_scope != "fresh_training_features":
        raise ValueError("Track F accepts only fresh training-feature matrices")
    if set(features_by_voter) != set(VOTERS) or set(fitters) != set(VOTERS):
        raise ValueError("Track F requires the exact three-voter fresh roster")
    if len(labels) != N_ROWS or len(folds) != N_ROWS or len(row_ids) != N_ROWS or len(prompt_ids) != N_ROWS:
        raise ValueError("Fresh nested panel requires exactly 900 aligned rows")
    ids = tuple(str(value) for value in row_ids)
    prompts = tuple(str(value) for value in prompt_ids)
    if len(set(ids)) != N_ROWS or len(set(prompts)) != 50:
        raise ValueError("Fresh panel row/prompt identities do not match Dev-50")
    fold_values = np.asarray(folds, dtype=np.int64)
    if set(fold_values.tolist()) != set(range(N_FOLDS)):
        raise ValueError("Fresh nested panel requires the frozen five folds")
    if any(int(np.count_nonzero(fold_values == fold)) != ROWS_PER_FOLD for fold in range(N_FOLDS)):
        raise ValueError("Each frozen fold must contain exactly 180 rows")
    prompt_fold: dict[str, int] = {}
    for prompt, fold in zip(prompts, fold_values.tolist()):
        prior = prompt_fold.setdefault(prompt, int(fold))
        if prior != int(fold):
            raise ValueError("A prompt is split across frozen folds")
    if any(sum(value == prompt for value in prompts) != 18 for prompt in set(prompts)):
        raise ValueError("Each Dev prompt must contribute its 18 canonical rows")
    y = _labels_to_indices(labels)
    if len(set(np.asarray(labels, dtype=object).tolist())) != N_LABELS:
        if set(y.tolist()) != set(range(N_LABELS)):
            raise ValueError("Fresh panel labels do not cover the canonical 18-label axis")
    feature_values: dict[str, np.ndarray] = {}
    for voter in VOTERS:
        matrix = np.asarray(features_by_voter[voter], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != N_ROWS or matrix.shape[1] == 0:
            raise ValueError(f"Fresh feature matrix for {voter} must have 900 rows")
        if not np.isfinite(matrix).all():
            raise ValueError(f"Fresh feature matrix for {voter} contains non-finite values")
        if not callable(getattr(fitters[voter], "fit", None)) or not callable(
            getattr(fitters[voter], "predict", None)
        ):
            raise TypeError(f"{voter} fitter must expose separate fit and predict methods")
        feature_values[voter] = np.ascontiguousarray(matrix, dtype=np.float64)
    return feature_values, y, fold_values, ids, prompts


def _make_fit_binding(
    *,
    voter: str,
    scope: str,
    excluded_folds: Sequence[int],
    training_folds: Sequence[int],
    fit_code: int,
    train_features_sha256: str,
    train_labels_sha256: str,
    train_row_ids_sha256: str,
    train_prompt_ids_sha256: str,
    model_sha256: str,
    fitter_code_sha256: str,
    config_sha256: str,
    seed_child_sha256: Sequence[str],
    seed_child_seeds: Sequence[int],
    carrier_sha256: str | None,
    fit_ids: Sequence[str],
    external_fit_ids: Sequence[str],
    external_fit_ids_by_source: Mapping[str, Sequence[str]],
) -> str:
    return _sha256_json(
        {
            "voter": voter,
            "scope": scope,
            "excluded_folds": [int(value) for value in excluded_folds],
            "training_folds": [int(value) for value in training_folds],
            "fit_code": int(fit_code),
            "train_features_sha256": train_features_sha256,
            "train_labels_sha256": train_labels_sha256,
            "train_row_ids_sha256": train_row_ids_sha256,
            "train_prompt_ids_sha256": train_prompt_ids_sha256,
            "model_sha256": model_sha256,
            "fitter_code_sha256": fitter_code_sha256,
            "config_sha256": config_sha256,
            "seed_child_sha256": list(seed_child_sha256),
            "seed_child_seeds": [int(value) for value in seed_child_seeds],
            "carrier_sha256": carrier_sha256,
            "fit_ids": list(fit_ids),
            "external_fit_ids": list(external_fit_ids),
            "external_fit_ids_by_source": {
                str(source): list(values) for source, values in external_fit_ids_by_source.items()
            },
        }
    )


def _fit_one_split(
    *,
    voter: str,
    fitter: SplitFitter,
    features: np.ndarray,
    label_indices: np.ndarray,
    folds: np.ndarray,
    row_ids: tuple[str, ...],
    prompt_ids: tuple[str, ...],
    excluded_folds: tuple[int, ...],
    scope: str,
    fit_code: int,
) -> tuple[SplitFitArtifact, str, dict[str, Any], np.ndarray]:
    train_mask = ~np.isin(folds, np.asarray(excluded_folds, dtype=np.int64))
    train_indices = np.flatnonzero(train_mask)
    if len(train_indices) == 0 or set(folds[train_indices].tolist()) & set(excluded_folds):
        raise ValueError("Split fit rows violate their fold exclusions")
    train_features = np.array(features[train_indices], dtype=np.float64, order="C", copy=True)
    train_labels = np.array(label_indices[train_indices], dtype=np.int64, order="C", copy=True)
    train_ids = tuple(row_ids[index] for index in train_indices)
    train_prompts = tuple(prompt_ids[index] for index in train_indices)
    train_features.setflags(write=False)
    train_labels.setflags(write=False)
    training_folds = tuple(sorted(int(value) for value in set(folds[train_indices].tolist())))
    train_features_sha = _array_sha256(train_features, dtype="<f8")
    train_labels_sha = _array_sha256(train_labels, dtype="<i8")
    train_ids_sha = _sha256_json(list(train_ids))
    train_prompts_sha = _sha256_json(list(train_prompts))
    context: dict[str, Any] = {
        "voter": voter,
        "scope": scope,
        "excluded_folds": list(excluded_folds),
        "training_folds": list(training_folds),
        "fit_code": int(fit_code),
        "seed_base": 20261207,
        "fit_seed": 20261207 + int(fit_code),
        "prep_seed": 20261207 + int(fit_code),
        "head_and_mask_seed": 20261207 + 10 * int(fit_code),
        "h02_seed_children": [20261207, 20261208] if voter == VOTERS[2] else [],
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }
    artifact = fitter.fit(
        train_features,
        train_labels,
        row_ids=train_ids,
        prompt_ids=train_prompts,
        context=context,
    )
    if not isinstance(artifact, SplitFitArtifact):
        raise TypeError("Split fitter must return a SplitFitArtifact")
    hashes = [artifact.model_sha256, artifact.fitter_code_sha256, artifact.config_sha256]
    if artifact.carrier_sha256 is not None:
        hashes.append(artifact.carrier_sha256)
    hashes.extend(artifact.seed_child_sha256)
    if any(not isinstance(value, str) or not _SHA256_RE.fullmatch(value) for value in hashes):
        raise ValueError("Fitter-attached model, carrier, code, config, and seed hashes must be SHA-256")
    if voter == VOTERS[2] and len(artifact.seed_child_sha256) != 2:
        raise ValueError("Fresh H02 must attach both registered seed-child hashes")
    if voter == VOTERS[2] and artifact.seed_child_seeds != (20261207, 20261208):
        raise ValueError("Fresh H02 must attach the two registered seed values")
    if voter != VOTERS[2] and (artifact.seed_child_sha256 or artifact.seed_child_seeds):
        raise ValueError("Only the fresh H02 voter has two seed children")
    if voter in (VOTERS[1], VOTERS[2]) and artifact.carrier_sha256 is None:
        raise ValueError(f"{voter} must attach its fit-only carrier digest")
    fit_ids, external_fit_ids, external_fit_ids_by_source = _resolve_d2_lineage(
        fitter,
        artifact,
        excluded_folds=excluded_folds,
        official_train_ids=train_ids,
    )
    fit_id = _make_fit_binding(
        voter=voter,
        scope=scope,
        excluded_folds=excluded_folds,
        training_folds=training_folds,
        fit_code=fit_code,
        train_features_sha256=train_features_sha,
        train_labels_sha256=train_labels_sha,
        train_row_ids_sha256=train_ids_sha,
        train_prompt_ids_sha256=train_prompts_sha,
        model_sha256=artifact.model_sha256,
        fitter_code_sha256=artifact.fitter_code_sha256,
        config_sha256=artifact.config_sha256,
        seed_child_sha256=artifact.seed_child_sha256,
        seed_child_seeds=artifact.seed_child_seeds,
        carrier_sha256=artifact.carrier_sha256,
        fit_ids=fit_ids,
        external_fit_ids=external_fit_ids,
        external_fit_ids_by_source=external_fit_ids_by_source,
    )
    fit_metadata = {
        "voter": voter,
        "scope": scope,
        "excluded_folds": [int(value) for value in excluded_folds],
        "training_folds": list(training_folds),
        "fit_code": int(fit_code),
        "train_features_sha256": train_features_sha,
        "train_labels_sha256": train_labels_sha,
        "train_row_ids_sha256": train_ids_sha,
        "train_prompt_ids_sha256": train_prompts_sha,
        "fit_ids": list(fit_ids),
        "external_fit_ids": list(external_fit_ids),
        "external_fit_ids_by_source": {
            source: list(values) for source, values in external_fit_ids_by_source.items()
        },
        "fit_ids_sha256": _sha256_json(list(fit_ids)),
        "external_fit_ids_sha256": _sha256_json(list(external_fit_ids)),
        "d2_fit_ids_sha256": _sha256_json([*fit_ids, *external_fit_ids]),
        "model_sha256": artifact.model_sha256,
        "fitter_code_sha256": artifact.fitter_code_sha256,
        "config_sha256": artifact.config_sha256,
        "seed_child_sha256": list(artifact.seed_child_sha256),
        "seed_child_seeds": [int(value) for value in artifact.seed_child_seeds],
        "fit_id": fit_id,
        "fitter_attached": True,
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }
    return artifact, fit_id, fit_metadata, train_indices


def _prediction_node(
    *,
    voter: str,
    fit_artifact: SplitFitArtifact,
    fitter: SplitFitter,
    fit_id: str,
    fit_node_id: str,
    features: np.ndarray,
    target_fold: int,
    excluded_folds: tuple[int, ...],
    scope: str,
    row_ids: tuple[str, ...],
    prompt_ids: tuple[str, ...],
    target_indices: np.ndarray,
    context_base: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    target_features = np.array(features[target_indices], dtype=np.float64, order="C", copy=True)
    target_features.setflags(write=False)
    target_ids = tuple(row_ids[index] for index in target_indices)
    target_prompts = tuple(prompt_ids[index] for index in target_indices)
    context = dict(context_base)
    context["target_fold"] = int(target_fold)
    raw = fitter.predict(
        fit_artifact,
        target_features,
        row_ids=target_ids,
        prompt_ids=target_prompts,
        context=context,
    )
    probs = _normalize_leaf_probabilities(np.asarray(raw, dtype=np.float64), name=f"{voter} prediction")
    if probs.shape != (len(target_indices), N_LABELS):
        raise ValueError(f"{voter} returned the wrong prediction row count")
    logits = np.log(probs)
    kind = "outer_prediction" if scope == "outer" else "directed_inner_slice"
    if kind == "outer_prediction":
        node_id = f"prediction:{voter}:outer:{target_fold}"
    else:
        node_id = f"slice:{voter}:target:{target_fold}:excluded:{excluded_folds[0]}-{excluded_folds[1]}"
    metadata = {
        "node_id": node_id,
        "node_type": kind,
        "parents": [fit_node_id],
        "voter": voter,
        "fit_id": fit_id,
        "scope": scope,
        "excluded_folds": list(excluded_folds),
        "target_fold": int(target_fold),
        "target_ids": list(target_ids),
        "target_prompt_id_sha256": _sha256_json(list(target_prompts)),
        "target_rows": int(len(target_indices)),
        "logits_sha256": _logits_sha256(logits),
        "source": "fresh_split_fitter",
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }
    return probs, logits, metadata


def _check_lineage_ancestors(
    node_id: str,
    *,
    node_map: Mapping[str, Mapping[str, Any]],
    excluded_folds: set[int],
) -> None:
    visited: set[str] = set()
    stack = list(node_map[node_id].get("parents", []))
    while stack:
        ancestor_id = stack.pop()
        if ancestor_id in visited:
            continue
        visited.add(ancestor_id)
        ancestor = node_map[ancestor_id]
        if ancestor.get("node_type") in _FIT_NODE_TYPES:
            fit_folds = set(int(value) for value in ancestor.get("training_folds", []))
            if fit_folds & excluded_folds:
                raise ValueError("Contaminated transitive fit ancestor overlaps exclusions")
        stack.extend(ancestor.get("parents", []))


def verify_r10_provenance_dag(
    dag: ProvenanceDAG,
    *,
    logits_by_node: Mapping[str, np.ndarray] | None,
    prompt_ids_by_row_id: Mapping[str, str] | None,
    labels_by_row_id: Mapping[str, Any] | None,
    phase: str = "complete",
) -> dict[str, Any]:
    """Fail-closed validation of the exact fresh three-voter nested lineage."""
    if not isinstance(dag, ProvenanceDAG) or dag.schema_version != 1:
        raise ValueError("Track F requires a supported ProvenanceDAG")
    if phase not in {"pre_calibration", "complete"}:
        raise ValueError("Unknown Track F provenance verification phase")
    native = dag.to_dict()
    nodes = native["nodes"]
    if not nodes:
        raise ValueError("Track F provenance DAG is empty")
    node_map: dict[str, dict[str, Any]] = {}
    for node in nodes:
        if not isinstance(node, dict):
            raise TypeError("Track F DAG nodes must be JSON objects")
        _assert_json_native(node)
        node_id = node.get("node_id")
        node_type = node.get("node_type")
        if not isinstance(node_id, str) or not node_id or node_id in node_map:
            raise ValueError("Track F DAG has duplicate or missing node IDs")
        if node_type not in _ALLOWED_NODE_TYPES:
            raise ValueError("Track F DAG contains an unknown node type")
        if node.get("scope_tag") != SCOPE_TAG or node.get("submission_clearance") != SUBMISSION_CLEARANCE:
            raise ValueError("Track F DAG scope labels are invalid")
        source = str(node.get("source", "")).casefold()
        if "global_oof" in source or "outer_oof" in source:
            raise ValueError("Foreign OOF lineage is forbidden in the fresh panel")
        node_map[node_id] = node
    if logits_by_node is None:
        raise ValueError("Prediction payloads are required to recompute every logit digest")
    if prompt_ids_by_row_id is None or len(prompt_ids_by_row_id) != N_ROWS:
        raise ValueError("Canonical row-to-prompt identities are required for lineage verification")
    if any(
        not isinstance(row_id, str) or not isinstance(prompt_id, str)
        for row_id, prompt_id in prompt_ids_by_row_id.items()
    ):
        raise ValueError("Canonical prompt identity map must contain native strings")
    prompt_map = dict(prompt_ids_by_row_id)
    if len(prompt_map) != N_ROWS or len(set(prompt_map.values())) != 50:
        raise ValueError("Canonical prompt identity map is incomplete")
    prompt_counts: dict[str, int] = {}
    for prompt_id in prompt_map.values():
        prompt_counts[prompt_id] = prompt_counts.get(prompt_id, 0) + 1
    if set(prompt_counts.values()) != {18}:
        raise ValueError("Canonical prompt map must bind 18 rows per Dev prompt")
    label_map: dict[str, int] | None = None
    if phase == "complete":
        if labels_by_row_id is None or set(labels_by_row_id) != set(prompt_map):
            raise ValueError("Canonical labels are required to recompute inner calibration fits")
        label_map = {
            str(row_id): int(label)
            for row_id, label in zip(
                prompt_map,
                _labels_to_indices([labels_by_row_id[row_id] for row_id in prompt_map]),
            )
        }
    expected_payload_nodes = {
        node_id
        for node_id, node in node_map.items()
        if node.get("node_type") in _PREDICTION_NODE_TYPES
    }
    if set(logits_by_node) != expected_payload_nodes:
        raise ValueError("Missing or extra prediction payloads in Track F verification")
    for node_id in expected_payload_nodes:
        payload = np.asarray(logits_by_node[node_id])
        if payload.shape[0] != int(node_map[node_id].get("target_rows", -1)):
            raise ValueError("Track F prediction payload row count mismatch")
        if _logits_sha256(payload) != node_map[node_id].get("logits_sha256"):
            raise ValueError("Track F prediction payload digest mismatch")
    for node_id, node in node_map.items():
        parents = node.get("parents")
        if not isinstance(parents, list) or len(parents) != len(set(parents)):
            raise ValueError("Track F DAG has malformed or duplicate parent edges")
        if any(parent not in node_map for parent in parents):
            raise ValueError("Track F DAG has a stale parent reference")
        if node_id in parents:
            raise ValueError("Track F DAG contains a self-cycle")

    visit_state: dict[str, int] = {}

    def visit(node_id: str) -> None:
        state = visit_state.get(node_id, 0)
        if state == 1:
            raise ValueError("Track F DAG contains a cycle")
        if state == 2:
            return
        visit_state[node_id] = 1
        for parent in node_map[node_id].get("parents", []):
            visit(parent)
        visit_state[node_id] = 2

    for node_id in node_map:
        visit(node_id)

    by_type: dict[str, list[dict[str, Any]]] = {
        node_type: [node for node in nodes if node["node_type"] == node_type]
        for node_type in _ALLOWED_NODE_TYPES
    }
    carrier_voters = {str(node.get("voter")) for node in by_type["carrier_fit"]}
    required_carrier_voters = {VOTERS[1], VOTERS[2]}
    if not carrier_voters.issubset(set(VOTERS)) or not required_carrier_voters.issubset(carrier_voters):
        raise ValueError("Track F carrier roster is missing C02/H02 or has a foreign voter")
    expected_calibration_count = 0 if phase == "pre_calibration" else 10
    expected_pooled_count = 0 if phase == "pre_calibration" else 3
    expected_counts = {
        "carrier_fit": 15 * len(carrier_voters),
        "outer_fit": 15,
        "inner_pair_fit": 30,
        "outer_prediction": 15,
        "directed_inner_slice": 60,
        "calibration_fit": expected_calibration_count,
        "pooled_outer_prediction": expected_pooled_count,
    }
    if {key: len(by_type[key]) for key in expected_counts} != expected_counts:
        raise ValueError("Track F DAG has missing or extra node coverage")

    model_fits = by_type["outer_fit"] + by_type["inner_pair_fit"]
    if {str(node.get("voter")) for node in model_fits} != set(VOTERS):
        raise ValueError("Track F DAG has duplicate, missing, or foreign voters")
    fit_nodes_by_id: dict[str, dict[str, Any]] = {}
    fit_metadata_by_id: dict[str, dict[str, Any]] = {}
    external_roster: tuple[str, ...] | None = None
    external_roster_by_source: dict[str, tuple[str, ...]] | None = None
    for node in model_fits:
        fit_id = node.get("fit_id")
        if not isinstance(fit_id, str) or fit_id in fit_nodes_by_id:
            raise ValueError("Track F split fit IDs are missing or duplicated")
        if not node.get("fitter_attached"):
            raise ValueError("Track F split fit lacks fitter-attached provenance")
        fit_ids = node.get("fit_ids")
        external_fit_ids = node.get("external_fit_ids")
        external_by_source = node.get("external_fit_ids_by_source")
        if not isinstance(fit_ids, list) or not all(isinstance(value, str) for value in fit_ids):
            raise ValueError("Track F split fit is missing its Official D2 fit IDs")
        if not isinstance(external_fit_ids, list) or not all(
            isinstance(value, str) for value in external_fit_ids
        ):
            raise ValueError("Track F split fit is missing its external D2 fit IDs")
        if not isinstance(external_by_source, dict) or set(external_by_source) != {"p1", "p2"}:
            raise ValueError("Track F external fit IDs must be separated by P1 and P2")
        if any(
            not isinstance(external_by_source[source], list)
            or not all(isinstance(value, str) for value in external_by_source[source])
            for source in ("p1", "p2")
        ):
            raise ValueError("Track F P1/P2 fit ID lists must contain native strings")
        if len(fit_ids) != N_ROWS - ROWS_PER_FOLD * len(node.get("excluded_folds", [])):
            raise ValueError("Track F Official D2 fit ID count disagrees with fold exclusions")
        if len(fit_ids) != len(set(fit_ids)) or len(external_fit_ids) != len(set(external_fit_ids)):
            raise ValueError("Track F D2 fit ID lists contain duplicates")
        if set(fit_ids) & set(external_fit_ids):
            raise ValueError("Track F Official and external D2 IDs overlap")
        if any(len(external_by_source[source]) != EXTERNAL_FIT_COUNTS[source] for source in EXTERNAL_FIT_COUNTS):
            raise ValueError("Track F external D2 IDs do not match the frozen P1/P2 roster sizes")
        flattened_external = [*external_by_source["p1"], *external_by_source["p2"]]
        if flattened_external != external_fit_ids:
            raise ValueError("Track F external_fit_ids do not equal the P1/P2 union")
        if len(set(flattened_external)) != len(flattened_external) or set(fit_ids) & set(flattened_external):
            raise ValueError("Track F external P1/P2 D2 IDs overlap")
        if node.get("fit_ids_sha256") != _sha256_json(fit_ids):
            raise ValueError("Track F Official D2 fit ID digest mismatch")
        if node.get("external_fit_ids_sha256") != _sha256_json(external_fit_ids):
            raise ValueError("Track F external D2 fit ID digest mismatch")
        if node.get("d2_fit_ids_sha256") != _sha256_json([*fit_ids, *external_fit_ids]):
            raise ValueError("Track F full D2 fit ID digest mismatch")
        if node.get("train_row_ids_sha256") != _sha256_json(fit_ids):
            raise ValueError("Track F Official D2 IDs disagree with split training IDs")
        if any(row_id not in prompt_map for row_id in fit_ids):
            raise ValueError("Track F Official D2 IDs contain an unknown Dev row")
        if _sha256_json([prompt_map[row_id] for row_id in fit_ids]) != node.get("train_prompt_ids_sha256"):
            raise ValueError("Track F Official fit prompt digest mismatch")
        current_external = tuple(external_fit_ids)
        current_by_source = {
            source: tuple(external_by_source[source]) for source in ("p1", "p2")
        }
        if external_roster is None:
            external_roster = current_external
            external_roster_by_source = current_by_source
        elif external_roster != current_external or external_roster_by_source != current_by_source:
            raise ValueError("Track F voters or splits disagree on the complete external D2 IDs")
        exclusions = [int(value) for value in node.get("excluded_folds", [])]
        training_folds = [int(value) for value in node.get("training_folds", [])]
        if set(training_folds) & set(exclusions):
            raise ValueError("A Track F split fit contains an excluded fold")
        if set(training_folds) != set(range(N_FOLDS)) - set(exclusions):
            raise ValueError("A Track F split fit has incomplete authoritative fold coverage")
        for hash_name in (
            "train_features_sha256",
            "train_labels_sha256",
            "train_row_ids_sha256",
            "train_prompt_ids_sha256",
            "model_sha256",
            "fitter_code_sha256",
            "config_sha256",
        ):
            if not isinstance(node.get(hash_name), str) or not _SHA256_RE.fullmatch(node[hash_name]):
                raise ValueError("Track F split fit is missing a valid attached digest")
        children = node.get("seed_child_sha256", [])
        child_seeds = node.get("seed_child_seeds", [])
        if node.get("voter") == VOTERS[2]:
            if len(children) != 2 or child_seeds != [20261207, 20261208]:
                raise ValueError("Fresh H02 provenance must include both seed children")
        elif children or child_seeds:
            raise ValueError("Unexpected seed children on a non-H02 voter")
        exclusions = [int(value) for value in node.get("excluded_folds", [])]
        if exclusions != sorted(set(exclusions)) or any(value not in range(N_FOLDS) for value in exclusions):
            raise ValueError("Track F fit exclusions are malformed")
        expected_code = exclusion_code(exclusions, scope=str(node.get("scope")))
        if int(node.get("fit_code", -1)) != expected_code:
            raise ValueError("Track F fit code does not match its exclusion set")
        binding = _make_fit_binding(
            voter=str(node["voter"]),
            scope=str(node["scope"]),
            excluded_folds=exclusions,
            training_folds=training_folds,
            fit_code=int(node["fit_code"]),
            train_features_sha256=str(node["train_features_sha256"]),
            train_labels_sha256=str(node["train_labels_sha256"]),
            train_row_ids_sha256=str(node["train_row_ids_sha256"]),
            train_prompt_ids_sha256=str(node["train_prompt_ids_sha256"]),
            model_sha256=str(node["model_sha256"]),
            fitter_code_sha256=str(node["fitter_code_sha256"]),
            config_sha256=str(node["config_sha256"]),
            seed_child_sha256=children,
            seed_child_seeds=child_seeds,
            carrier_sha256=node.get("carrier_sha256"),
            fit_ids=fit_ids,
            external_fit_ids=external_fit_ids,
            external_fit_ids_by_source=external_by_source,
        )
        if binding != fit_id:
            raise ValueError("Track F fitter-attached fit hash does not recompute")
        fit_nodes_by_id[fit_id] = node
        fit_metadata_by_id[fit_id] = node

    for node in by_type["outer_fit"]:
        if node.get("scope") != "outer" or len(node.get("excluded_folds", [])) != 1:
            raise ValueError("Malformed Track F outer fit")
    for node in by_type["inner_pair_fit"]:
        if node.get("scope") != "inner" or len(node.get("excluded_folds", [])) != 2:
            raise ValueError("Malformed Track F pair fit")
    outer_keys = {
        (str(node["voter"]), int(node["excluded_folds"][0])) for node in by_type["outer_fit"]
    }
    if outer_keys != {(voter, fold) for voter in VOTERS for fold in range(N_FOLDS)}:
        raise ValueError("Track F is missing an outer fit")
    pair_keys = {
        (str(node["voter"]), *tuple(int(value) for value in node["excluded_folds"]))
        for node in by_type["inner_pair_fit"]
    }
    expected_pairs = {
        (voter, left, right)
        for voter in VOTERS
        for left in range(N_FOLDS)
        for right in range(left + 1, N_FOLDS)
    }
    if pair_keys != expected_pairs:
        raise ValueError("Track F pair-fit coverage is incomplete or duplicated")

    carrier_nodes = by_type["carrier_fit"]
    carrier_by_fit: dict[str, list[dict[str, Any]]] = {}
    for carrier in carrier_nodes:
        fit_id = carrier.get("fit_id")
        if not isinstance(fit_id, str) or fit_id not in fit_nodes_by_id:
            raise ValueError("Track F carrier is detached from an authentic voter fit")
        if carrier.get("voter") not in carrier_voters or carrier.get("parents") != []:
            raise ValueError("Track F carrier voter or parent lineage is invalid")
        if carrier.get("fitter_attached") is not True:
            raise ValueError("Track F carrier node is not fitter-attached")
        if carrier.get("training_folds") != fit_nodes_by_id[fit_id].get("training_folds"):
            raise ValueError("Track F carrier fold lineage disagrees with its voter fit")
        if carrier.get("excluded_folds") != fit_nodes_by_id[fit_id].get("excluded_folds"):
            raise ValueError("Track F carrier exclusions disagree with its voter fit")
        if carrier.get("carrier_sha256") != fit_nodes_by_id[fit_id].get("carrier_sha256"):
            raise ValueError("Track F carrier digest disagrees with its attached voter fit")
        for hash_name in ("carrier_sha256", "fitter_code_sha256", "config_sha256"):
            if not isinstance(carrier.get(hash_name), str) or not _SHA256_RE.fullmatch(carrier[hash_name]):
                raise ValueError("Track F carrier node lacks its fitter-attached digest")
        carrier_by_fit.setdefault(fit_id, []).append(carrier)
    for fit in model_fits:
        attached = [parent for parent in fit.get("parents", []) if node_map[parent]["node_type"] == "carrier_fit"]
        required = fit.get("voter") in carrier_voters
        if (len(attached) == 1) != required:
            raise ValueError("Track F carrier parent coverage is incomplete")
        if required and attached[0] not in {item["node_id"] for item in carrier_by_fit.get(str(fit["fit_id"]), [])}:
            raise ValueError("Track F voter fit references a stale carrier node")
        if required != isinstance(fit.get("carrier_sha256"), str):
            raise ValueError("Track F carrier digest presence is inconsistent within a voter")
    expected_carrier_keys = {
        (voter, "outer", (fold,))
        for voter in carrier_voters
        for fold in range(N_FOLDS)
    } | {
        (voter, "inner", (left, right))
        for voter in carrier_voters
        for left in range(N_FOLDS)
        for right in range(left + 1, N_FOLDS)
    }
    actual_carrier_keys = {
        (
            str(node.get("voter")),
            str(node.get("scope")),
            tuple(int(value) for value in node.get("excluded_folds", [])),
        )
        for node in carrier_nodes
    }
    if actual_carrier_keys != expected_carrier_keys:
        raise ValueError("Every carrier-enabled voter must cover all 5 outer and 10 pair fits")

    expected_predictions = {
        (voter, fold) for voter in VOTERS for fold in range(N_FOLDS)
    }
    outer_predictions = by_type["outer_prediction"]
    actual_predictions = {
        (str(node.get("voter")), int(node.get("target_fold", -1))) for node in outer_predictions
    }
    if actual_predictions != expected_predictions:
        raise ValueError("Track F outer prediction coverage is incomplete")
    for node in outer_predictions:
        if len(node.get("parents", [])) != 1:
            raise ValueError("Outer prediction must have exactly one fresh outer-fit parent")
        parent = node_map[node["parents"][0]]
        if parent.get("node_type") != "outer_fit" or parent.get("fit_id") != node.get("fit_id"):
            raise ValueError("Outer prediction has a stale or mismatched fit parent")
        fold = int(node["target_fold"])
        if node.get("excluded_folds") != [fold] or len(node.get("target_ids", [])) != ROWS_PER_FOLD:
            raise ValueError("Outer prediction target rows do not match its excluded fold")
        target_ids = [str(value) for value in node["target_ids"]]
        if len(set(target_ids)) != ROWS_PER_FOLD or any(value not in prompt_map for value in target_ids):
            raise ValueError("Outer prediction target IDs are not authoritative")
        if _sha256_json([prompt_map[value] for value in target_ids]) != node.get("target_prompt_id_sha256"):
            raise ValueError("Outer prediction prompt digest mismatch")
        _check_lineage_ancestors(node["node_id"], node_map=node_map, excluded_folds={fold})

    expected_directed = {
        (voter, target, left, right)
        for voter in VOTERS
        for left in range(N_FOLDS)
        for right in range(left + 1, N_FOLDS)
        for target in (left, right)
    }
    directed = by_type["directed_inner_slice"]
    actual_directed = {
        (
            str(node.get("voter")),
            int(node.get("target_fold", -1)),
            *tuple(int(value) for value in node.get("excluded_folds", [])),
        )
        for node in directed
    }
    if actual_directed != expected_directed:
        raise ValueError("Track F directed inner-slice coverage is incomplete or swapped")
    outer_ids = {
        (str(node["voter"]), int(node["target_fold"])): tuple(node["target_ids"])
        for node in outer_predictions
    }
    canonical_fold_ids = {fold: outer_ids[(VOTERS[0], fold)] for fold in range(N_FOLDS)}
    row_to_fold: dict[str, int] = {}
    for fold, fold_ids in canonical_fold_ids.items():
        for row_id in fold_ids:
            if row_id in row_to_fold:
                raise ValueError("Track F outer predictions duplicate a canonical target ID")
            row_to_fold[str(row_id)] = fold
    if set(row_to_fold) != set(prompt_map):
        raise ValueError("Track F outer predictions do not cover the verified Dev-50 IDs")
    for node in model_fits:
        exclusions = set(int(value) for value in node["excluded_folds"])
        expected_fit_ids = [row_id for row_id in prompt_map if row_to_fold[row_id] not in exclusions]
        if node.get("fit_ids") != expected_fit_ids:
            raise ValueError("D2 Official fit_ids do not match the authoritative fold exclusions")
        if set(node.get("external_fit_ids", [])) & set(prompt_map):
            raise ValueError("D2 external_fit_ids contain an Official Dev row")
    for node in directed:
        if len(node.get("parents", [])) != 1:
            raise ValueError("Directed slice must have exactly one unordered-pair fit parent")
        parent = node_map[node["parents"][0]]
        if parent.get("node_type") != "inner_pair_fit" or parent.get("fit_id") != node.get("fit_id"):
            raise ValueError("Directed slice has a stale or mismatched pair-fit parent")
        target = int(node["target_fold"])
        excluded = [int(value) for value in node.get("excluded_folds", [])]
        if excluded != parent.get("excluded_folds") or target not in excluded:
            raise ValueError("Directed slice does not match its symmetric pair exclusion")
        target_ids = tuple(node.get("target_ids", []))
        if len(target_ids) != ROWS_PER_FOLD or target_ids != outer_ids[(str(node["voter"]), target)]:
            raise ValueError("Directed slice target IDs differ from their canonical fold")
        if any(value not in prompt_map for value in target_ids):
            raise ValueError("Directed slice target IDs are not authoritative")
        if _sha256_json([prompt_map[value] for value in target_ids]) != node.get("target_prompt_id_sha256"):
            raise ValueError("Directed slice prompt digest mismatch")
        _check_lineage_ancestors(node["node_id"], node_map=node_map, excluded_folds=set(excluded))

    if phase == "pre_calibration":
        return {
            "status": "R10_F_PRECALIBRATION_PROVENANCE_VERIFIED",
            "voters": list(VOTERS),
            "carrier_voters": sorted(carrier_voters),
            "carrier_fits": len(carrier_nodes),
            "outer_fits": len(by_type["outer_fit"]),
            "inner_pair_fits": len(by_type["inner_pair_fit"]),
            "directed_inner_slices": len(directed),
            "outer_predictions": len(outer_predictions),
            "calibration_fits": 0,
            "pooled_readouts": 0,
            "scope_tag": SCOPE_TAG,
            "submission_clearance": SUBMISSION_CLEARANCE,
        }

    calibrations = by_type["calibration_fit"]
    calibration_keys = {
        (int(node["excluded_folds"][0]), str(node.get("readout")))
        for node in calibrations
        if len(node.get("excluded_folds", [])) == 1
    }
    expected_calibration_keys = {
        (fold, readout)
        for fold in range(N_FOLDS)
        for readout in (READOUT_B0, READOUT_JOINT)
    }
    if calibration_keys != expected_calibration_keys:
        raise ValueError("Track F requires nested joint and B=0 calibration fits for every outer fold")
    slice_lookup = {
        (
            str(node["voter"]),
            int(node["target_fold"]),
            tuple(sorted(int(value) for value in node["excluded_folds"])),
        ): node
        for node in directed
    }
    for calibration in calibrations:
        fold = int(calibration["excluded_folds"][0])
        readout = str(calibration["readout"])
        expected_parents = {
            slice_lookup[(voter, target, tuple(sorted((target, fold))))]["node_id"]
            for voter in VOTERS
            for target in range(N_FOLDS)
            if target != fold
        }
        if set(calibration.get("parents", [])) != expected_parents:
            raise ValueError("Calibration has missing or extra double-excluded inner slices")
        if calibration.get("inner_rows") != INNER_ROWS_PER_OUTER:
            raise ValueError("Calibration must use exactly 720 double-excluded rows")
        expected_ids = [
            row_id
            for target in range(N_FOLDS)
            if target != fold
            for row_id in outer_ids[(VOTERS[0], target)]
        ]
        if calibration.get("inner_target_ids") != expected_ids:
            raise ValueError("Calibration inner target row order is incomplete")
        if _sha256_json([prompt_map[value] for value in expected_ids]) != calibration.get(
            "inner_prompt_id_sha256"
        ):
            raise ValueError("Calibration inner prompt digest mismatch")
        inner_labels = np.asarray([label_map[value] for value in expected_ids], dtype=np.int64)
        if _array_sha256(inner_labels, dtype="<i8") != calibration.get("inner_labels_sha256"):
            raise ValueError("Calibration labels do not match their attached digest")
        _check_lineage_ancestors(
            calibration["node_id"], node_map=node_map, excluded_folds={fold}
        )
        if calibration.get("readouts") != [readout] or readout not in (READOUT_B0, READOUT_JOINT):
            raise ValueError("Calibration node does not identify exactly one fitted readout")
        config = calibration.get("solver_config")
        if config != _calibration_solver_config() or calibration.get("solver_config_sha256") != _sha256_json(config):
            raise ValueError("Track F calibration solver configuration changed")
        fit_result = calibration.get("fit_result")
        if not isinstance(fit_result, dict) or calibration.get("fit_result_sha256") != _sha256_json(fit_result):
            raise ValueError("Track F calibration fit result digest mismatch")
        a_value = float(fit_result.get("A", -1.0))
        b_value = float(fit_result.get("B", -1.0))
        if not A_BOUNDS[0] <= a_value <= A_BOUNDS[1] or not B_BOUNDS[0] <= b_value <= B_BOUNDS[1]:
            raise ValueError("Track F calibration coefficients violate frozen bounds")
        if readout == READOUT_B0 and b_value != 0.0:
            raise ValueError("Refitted B=0 calibration has a nonzero auxiliary coefficient")
        inner_probs = {
            voter: np.vstack(
                [
                    _softmax(
                        np.asarray(
                            logits_by_node[
                                slice_lookup[
                                    (voter, target, tuple(sorted((target, fold))))
                                ]["node_id"]
                            ]
                        )
                    )
                    for target in range(N_FOLDS)
                    if target != fold
                ]
            )
            for voter in VOTERS
        }
        anchor_inner = equal_log_pool((inner_probs[VOTERS[0]], inner_probs[VOTERS[2]]))
        recomputed_fit = (
            fit_temperature_a(anchor_inner, inner_labels)
            if readout == READOUT_B0
            else fit_joint_ab(anchor_inner, inner_probs[VOTERS[1]], inner_labels)
        )
        if set(fit_result) != set(recomputed_fit):
            raise ValueError("Calibration fit metadata has missing or extra solver fields")
        for result_key, expected_value in recomputed_fit.items():
            actual_value = fit_result.get(result_key)
            if isinstance(expected_value, float):
                if not isinstance(actual_value, (int, float)) or not math.isclose(
                    float(actual_value), expected_value, rel_tol=0.0, abs_tol=1e-9
                ):
                    raise ValueError("Calibration coefficients or objective do not recompute")
            elif actual_value != expected_value:
                raise ValueError("Calibration solver status does not recompute")
        fit_digest = _calibration_fit_digest(
            outer_fold=fold,
            readout=readout,
            parent_ids=calibration["parents"],
            target_ids=expected_ids,
            prompt_digest=str(calibration["inner_prompt_id_sha256"]),
            labels_digest=str(calibration["inner_labels_sha256"]),
            config_digest=str(calibration["solver_config_sha256"]),
            fit_result=fit_result,
        )
        if calibration.get("fit_id") != fit_digest or not calibration.get("fitter_attached"):
            raise ValueError("Track F calibration fit identity is stale or unattached")

    pooled = by_type["pooled_outer_prediction"]
    if {node.get("readout") for node in pooled} != set(READOUTS):
        raise ValueError("Track F pooled outputs do not match the registered readout roster")
    calibration_ids_by_readout: dict[str, set[str]] = {
        readout: {node["node_id"] for node in calibrations if node.get("readout") == readout}
        for readout in (READOUT_B0, READOUT_JOINT)
    }
    full_id_roster = tuple(
        row_id
        for fold in range(N_FOLDS)
        for row_id in outer_ids[(VOTERS[0], fold)]
    )
    if len(set(full_id_roster)) != N_ROWS:
        raise ValueError("Track F pooled outer target IDs are not unique")
    for node in pooled:
        readout = str(node["readout"])
        outer_voters = ANCHOR_VOTERS if readout == READOUT_FIXED else VOTERS
        expected_pooled_parents = {
            outer_lookup["node_id"]
            for outer_lookup in outer_predictions
            if outer_lookup.get("voter") in outer_voters
        }
        expected_calibration_ids = calibration_ids_by_readout.get(readout, set())
        expected_pooled_parents |= expected_calibration_ids
        if set(node.get("parents", [])) != expected_pooled_parents:
            raise ValueError("Pooled output has missing or extra outer predictions/calibrators")
        if set(node.get("calibration_fit_ids", [])) != expected_calibration_ids:
            raise ValueError("Pooled output calibration dependencies do not match its readout")
        if (
            node.get("target_rows") != N_ROWS
            or len(node.get("target_ids", [])) != N_ROWS
            or set(node.get("target_ids", [])) != set(full_id_roster)
        ):
            raise ValueError("Pooled output does not cover the canonical 900 rows")
        if _sha256_json([prompt_map[str(value)] for value in node["target_ids"]]) != node.get(
            "target_prompt_id_sha256"
        ):
            raise ValueError("Pooled output prompt digest mismatch")

    return {
        "status": "R10_F_PROVENANCE_VERIFIED",
        "voters": list(VOTERS),
        "carrier_voters": sorted(carrier_voters),
        "carrier_fits": len(carrier_nodes),
        "outer_fits": len(by_type["outer_fit"]),
        "inner_pair_fits": len(by_type["inner_pair_fit"]),
        "directed_inner_slices": len(directed),
        "outer_predictions": len(outer_predictions),
        "calibration_fits": len(calibrations),
        "pooled_readouts": len(pooled),
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }


def run_fresh_nested_panel(
    *,
    features_by_voter: Mapping[str, np.ndarray],
    labels: Sequence[Any],
    folds: Sequence[int],
    row_ids: Sequence[str],
    prompt_ids: Sequence[str],
    reference_p0_probabilities: np.ndarray,
    reference_p0_ids: Sequence[str],
    fitters: Mapping[str, SplitFitter],
    source_scope: str = "fresh_training_features",
) -> dict[str, Any]:
    """Fit the 45-model, 60-directed-slice panel and nested F03 controls."""
    features, y, fold_values, ids, prompts = _validate_panel_inputs(
        features_by_voter,
        labels,
        folds,
        row_ids,
        prompt_ids,
        fitters,
        source_scope,
    )
    if tuple(str(value) for value in reference_p0_ids) != ids:
        raise ValueError("Comparison-only p0 rows are not aligned to the fresh panel IDs")
    p0 = _normalize_leaf_probabilities(
        np.asarray(reference_p0_probabilities, dtype=np.float64), name="comparison-only p0"
    )
    if p0.shape != (N_ROWS, N_LABELS):
        raise ValueError("Comparison-only p0 must contain 900 aligned rows")
    dag_nodes: list[dict[str, Any]] = []
    payloads: dict[str, np.ndarray] = {}
    fit_hashes: dict[str, str] = {}
    fit_records: dict[str, dict[str, Any]] = {}
    outer_probs: dict[str, np.ndarray] = {
        voter: np.zeros((N_ROWS, N_LABELS), dtype=np.float64) for voter in VOTERS
    }
    outer_logits: dict[str, np.ndarray] = {
        voter: np.zeros((N_ROWS, N_LABELS), dtype=np.float64) for voter in VOTERS
    }
    inner_probs: dict[tuple[str, int, int], np.ndarray] = {}
    outer_pred_node_ids: dict[tuple[str, int], str] = {}
    slice_node_ids: dict[tuple[str, int, int], str] = {}
    fit_node_ids: dict[str, str] = {}

    def run_fit(
        voter: str, excluded: tuple[int, ...], scope: str
    ) -> tuple[SplitFitArtifact, str, str, np.ndarray, tuple[int, ...]]:
        fit_code = exclusion_code(excluded, scope=scope)
        artifact, fit_id, fit_meta, train_indices = _fit_one_split(
            voter=voter,
            fitter=fitters[voter],
            features=features[voter],
            label_indices=y,
            folds=fold_values,
            row_ids=ids,
            prompt_ids=prompts,
            excluded_folds=excluded,
            scope=scope,
            fit_code=fit_code,
        )
        key = (
            f"{voter}|outer|{excluded[0]}"
            if scope == "outer"
            else f"{voter}|inner|{excluded[0]}-{excluded[1]}"
        )
        fit_hashes[key] = fit_id
        fit_records[key] = _as_native(fit_meta)
        fit_node_type = "outer_fit" if scope == "outer" else "inner_pair_fit"
        fit_node_id = f"fit:{voter}:{scope}:{'-'.join(str(value) for value in excluded)}"
        parents: list[str] = []
        if artifact.carrier_sha256 is not None:
            carrier_node_id = f"carrier:{voter}:{scope}:{'-'.join(str(value) for value in excluded)}"
            carrier_node = {
                "node_id": carrier_node_id,
                "node_type": "carrier_fit",
                "parents": [],
                "voter": voter,
                "fit_id": fit_id,
                "scope": scope,
                "excluded_folds": list(excluded),
                "training_folds": list(fit_meta["training_folds"]),
                "fit_folds": list(fit_meta["training_folds"]),
                "carrier_sha256": artifact.carrier_sha256,
                "fitter_code_sha256": artifact.fitter_code_sha256,
                "config_sha256": artifact.config_sha256,
                "fitter_attached": True,
                "source": "fresh_fit_only_carrier",
                "scope_tag": SCOPE_TAG,
                "submission_clearance": SUBMISSION_CLEARANCE,
            }
            dag_nodes.append(carrier_node)
            parents.append(carrier_node_id)
        fit_node = {
            "node_id": fit_node_id,
            "node_type": fit_node_type,
            "parents": parents,
            "voter": voter,
            **fit_meta,
            "fit_folds": list(fit_meta["training_folds"]),
            "carrier_sha256": artifact.carrier_sha256,
            "source": "fresh_split_fit",
        }
        dag_nodes.append(fit_node)
        fit_node_ids[fit_id] = fit_node_id
        return artifact, fit_id, fit_node_id, train_indices, tuple(fit_meta["training_folds"])

    for voter in VOTERS:
        for fold in range(N_FOLDS):
            artifact, fit_id, fit_node_id, _, _ = run_fit(voter, (fold,), "outer")
            target_indices = np.flatnonzero(fold_values == fold)
            probs, logits, prediction_node = _prediction_node(
                voter=voter,
                fit_artifact=artifact,
                fitter=fitters[voter],
                fit_id=fit_id,
                fit_node_id=fit_node_id,
                features=features[voter],
                target_fold=fold,
                excluded_folds=(fold,),
                scope="outer",
                row_ids=ids,
                prompt_ids=prompts,
                target_indices=target_indices,
                context_base={"voter": voter, "scope": "outer", "excluded_folds": [fold]},
            )
            outer_probs[voter][target_indices] = probs
            outer_logits[voter][target_indices] = logits
            dag_nodes.append(prediction_node)
            payloads[prediction_node["node_id"]] = logits
            outer_pred_node_ids[(voter, fold)] = prediction_node["node_id"]

        for left in range(N_FOLDS):
            for right in range(left + 1, N_FOLDS):
                excluded = (left, right)
                artifact, fit_id, fit_node_id, _, _ = run_fit(voter, excluded, "inner")
                for target_fold in excluded:
                    target_indices = np.flatnonzero(fold_values == target_fold)
                    probs, logits, slice_node = _prediction_node(
                        voter=voter,
                        fit_artifact=artifact,
                        fitter=fitters[voter],
                        fit_id=fit_id,
                        fit_node_id=fit_node_id,
                        features=features[voter],
                        target_fold=target_fold,
                        excluded_folds=excluded,
                        scope="inner",
                        row_ids=ids,
                        prompt_ids=prompts,
                        target_indices=target_indices,
                        context_base={
                            "voter": voter,
                            "scope": "inner",
                            "excluded_folds": list(excluded),
                        },
                    )
                    key = (voter, target_fold, left if target_fold == right else right)
                    inner_probs[key] = probs
                    dag_nodes.append(slice_node)
                    payloads[slice_node["node_id"]] = logits
                    slice_node_ids[key] = slice_node["node_id"]

    pre_calibration_dag = ProvenanceDAG(nodes=list(dag_nodes))
    pre_calibration_verification = verify_r10_provenance_dag(
        pre_calibration_dag,
        logits_by_node=payloads,
        prompt_ids_by_row_id=dict(zip(ids, prompts)),
        labels_by_row_id=None,
        phase="pre_calibration",
    )

    readout_logits = {readout: np.zeros((N_ROWS, N_LABELS), dtype=np.float64) for readout in READOUTS}
    fold_calibrations: list[dict[str, Any]] = []
    calibration_node_ids: dict[tuple[int, str], str] = {}
    for outer_fold in range(N_FOLDS):
        inner_target_folds = [fold for fold in range(N_FOLDS) if fold != outer_fold]
        inner_indices = np.concatenate(
            [np.flatnonzero(fold_values == fold) for fold in inner_target_folds]
        )
        if len(inner_indices) != INNER_ROWS_PER_OUTER:
            raise RuntimeError("Track F internal fold construction violated 720-row contract")
        n_inner = np.vstack([inner_probs[(VOTERS[0], fold, outer_fold)] for fold in inner_target_folds])
        c_inner = np.vstack([inner_probs[(VOTERS[1], fold, outer_fold)] for fold in inner_target_folds])
        h_inner = np.vstack([inner_probs[(VOTERS[2], fold, outer_fold)] for fold in inner_target_folds])
        anchor_inner = equal_log_pool((n_inner, h_inner))
        labels_inner = y[inner_indices]
        joint = fit_joint_ab(anchor_inner, c_inner, labels_inner)
        temp = fit_temperature_a(anchor_inner, labels_inner)
        outer_indices = np.flatnonzero(fold_values == outer_fold)
        anchor_outer = equal_log_pool(
            (outer_probs[VOTERS[0]][outer_indices], outer_probs[VOTERS[2]][outer_indices])
        )
        auxiliary_outer = outer_probs[VOTERS[1]][outer_indices]
        fold_logits = {
            READOUT_FIXED: calibrate_logits(anchor_outer, auxiliary_outer, 1.0, 0.0),
            READOUT_B0: calibrate_logits(anchor_outer, auxiliary_outer, temp["A"], 0.0),
            READOUT_JOINT: calibrate_logits(anchor_outer, auxiliary_outer, joint["A"], joint["B"]),
        }
        for readout, logits in fold_logits.items():
            readout_logits[readout][outer_indices] = logits
        parent_slices = [
            slice_node_ids[(voter, target_fold, outer_fold)]
            for voter in VOTERS
            for target_fold in inner_target_folds
        ]
        target_ids = [ids[index] for index in inner_indices]
        inner_prompt_digest = _sha256_json([prompts[index] for index in inner_indices])
        inner_labels_digest = _array_sha256(labels_inner, dtype="<i8")
        solver_config = _calibration_solver_config()
        solver_config_digest = _sha256_json(solver_config)
        for readout, fit_result in ((READOUT_B0, temp), (READOUT_JOINT, joint)):
            fit_result_native = _as_native(fit_result)
            calibration_node_id = f"calibration:outer:{outer_fold}:{readout}"
            fit_id = _calibration_fit_digest(
                outer_fold=outer_fold,
                readout=readout,
                parent_ids=parent_slices,
                target_ids=target_ids,
                prompt_digest=inner_prompt_digest,
                labels_digest=inner_labels_digest,
                config_digest=solver_config_digest,
                fit_result=fit_result_native,
            )
            calibration_node = {
                "node_id": calibration_node_id,
                "node_type": "calibration_fit",
                "parents": list(parent_slices),
                "scope": "outer_calibration",
                "excluded_folds": [outer_fold],
                "inner_rows": INNER_ROWS_PER_OUTER,
                "inner_target_ids": target_ids,
                "inner_prompt_id_sha256": inner_prompt_digest,
                "inner_labels_sha256": inner_labels_digest,
                "anchor_voters": list(ANCHOR_VOTERS),
                "auxiliary_voter": AUXILIARY_VOTER,
                "readout": readout,
                "readouts": [readout],
                "registry_readout": REGISTRY_READOUTS[readout],
                "solver_config": solver_config,
                "solver_config_sha256": solver_config_digest,
                "fit_result": fit_result_native,
                "fit_result_sha256": _sha256_json(fit_result_native),
                "fit_id": fit_id,
                "fitter": "scipy.optimize.L-BFGS-B",
                "fitter_attached": True,
                "source": "double_excluded_fresh_inner_slices",
                "scope_tag": SCOPE_TAG,
                "submission_clearance": SUBMISSION_CLEARANCE,
            }
            dag_nodes.append(calibration_node)
            calibration_node_ids[(outer_fold, readout)] = calibration_node_id
        fold_calibrations.append(
            {
                "fold": int(outer_fold),
                "joint": joint,
                "refit_b0": temp,
                "calibration_node_ids": {
                    READOUT_JOINT: calibration_node_ids[(outer_fold, READOUT_JOINT)],
                    READOUT_B0: calibration_node_ids[(outer_fold, READOUT_B0)],
                },
                "inner_rows": int(len(inner_indices)),
            }
        )

    readouts: dict[str, np.ndarray] = {}
    oof_frames: dict[str, pd.DataFrame] = {}
    pooled_node_ids: list[str] = []
    for readout in READOUTS:
        logits = readout_logits[readout]
        probabilities = _softmax(logits)
        readouts[readout] = probabilities
        node_id = f"pooled:{readout}"
        output_voters = ANCHOR_VOTERS if readout == READOUT_FIXED else VOTERS
        calibration_ids = [
            calibration_node_ids[(fold, readout)]
            for fold in range(N_FOLDS)
            if (fold, readout) in calibration_node_ids
        ]
        node = {
            "node_id": node_id,
            "node_type": "pooled_outer_prediction",
            "parents": [
                *(outer_pred_node_ids[(voter, fold)] for voter in output_voters for fold in range(N_FOLDS)),
                *calibration_ids,
            ],
            "readout": readout,
            "registry_readout": REGISTRY_READOUTS[readout],
            "calibration_fit_ids": calibration_ids,
            "target_ids": list(ids),
            "target_prompt_id_sha256": _sha256_json(list(prompts)),
            "target_rows": N_ROWS,
            "logits_sha256": _logits_sha256(logits),
            "source": "fresh_fold_excluded_calibration",
            "scope_tag": SCOPE_TAG,
            "submission_clearance": SUBMISSION_CLEARANCE,
        }
        dag_nodes.append(node)
        pooled_node_ids.append(node_id)
        payloads[node_id] = logits
        oof_frames[readout] = canonical_oof_frame(
            row_ids=ids,
            prompt_ids=prompts,
            folds=fold_values,
            model=readout,
            probabilities=probabilities,
        )

    dag = ProvenanceDAG(nodes=dag_nodes)
    verification = verify_r10_provenance_dag(
        dag,
        logits_by_node=payloads,
        prompt_ids_by_row_id=dict(zip(ids, prompts)),
        labels_by_row_id=dict(zip(ids, y.tolist())),
    )
    per_fold_metrics: dict[str, dict[str, Any]] = {}
    p0_metric = _metric(y, p0)
    p0_fold_metrics: dict[int, dict[str, float | int]] = {}
    for fold in range(N_FOLDS):
        indices = np.flatnonzero(fold_values == fold)
        p0_fold_metrics[fold] = _metric(y[indices], p0[indices])
    for readout, probabilities in readouts.items():
        per_fold_metrics[readout] = {}
        for fold in range(N_FOLDS):
            indices = np.flatnonzero(fold_values == fold)
            candidate_fold = _metric(y[indices], probabilities[indices])
            candidate_fold["delta_hits_vs_p0"] = int(
                candidate_fold["exact_hits"] - p0_fold_metrics[fold]["exact_hits"]
            )
            candidate_fold["delta_nll_vs_p0"] = float(
                candidate_fold["mean_nll"] - p0_fold_metrics[fold]["mean_nll"]
            )
            per_fold_metrics[readout][str(fold)] = candidate_fold
        pooled_metric = _metric(y, probabilities)
        pooled_metric["delta_hits_vs_p0"] = int(pooled_metric["exact_hits"] - p0_metric["exact_hits"])
        pooled_metric["delta_nll_vs_p0"] = float(pooled_metric["mean_nll"] - p0_metric["mean_nll"])
        per_fold_metrics[readout]["pooled"] = pooled_metric
    joint_ll = float(per_fold_metrics[READOUT_JOINT]["pooled"]["mean_nll"])
    fixed_ll = float(per_fold_metrics[READOUT_FIXED]["pooled"]["mean_nll"])
    b0_ll = float(per_fold_metrics[READOUT_B0]["pooled"]["mean_nll"])
    complementarity_passed = joint_ll < fixed_ll and joint_ll < b0_ll
    return {
        "status": "R10_FRESH_NESTED_PANEL_COMPLETE",
        "voters": list(VOTERS),
        "fit_count": int(len(model_fits := [node for node in dag.nodes if node["node_type"] in _FIT_NODE_TYPES])),
        "directed_slice_count": int(len([node for node in dag.nodes if node["node_type"] == "directed_inner_slice"])),
        "fit_hashes": fit_hashes,
        "fit_records": fit_records,
        "outer_probabilities": outer_probs,
        "outer_logits": outer_logits,
        "readouts": readouts,
        "oof_frames": oof_frames,
        "per_fold_metrics": per_fold_metrics,
        "p0_comparison_only": {
            "reference": "r08_Row10_B8",
            "metrics": p0_metric,
            "readouts": {
                readout: {
                    "exact_hits": int(per_fold_metrics[readout]["pooled"]["exact_hits"]),
                    "delta_hits": int(per_fold_metrics[readout]["pooled"]["delta_hits_vs_p0"]),
                    "mean_nll": float(per_fold_metrics[readout]["pooled"]["mean_nll"]),
                    "delta_nll": float(per_fold_metrics[readout]["pooled"]["delta_nll_vs_p0"]),
                }
                for readout in READOUTS
            },
            "source_used_for_fit_or_calibration": False,
        },
        "complementarity_gate": {
            "status": "PASS" if complementarity_passed else "REJECT_COMPLEMENTARITY",
            "strictly_better_than_fixed": bool(joint_ll < fixed_ll),
            "strictly_better_than_refit_b0": bool(joint_ll < b0_ll),
            "joint_pooled_outer_nll": joint_ll,
            "fixed_pooled_outer_nll": fixed_ll,
            "refit_b0_pooled_outer_nll": b0_ll,
        },
        "fold_calibrations": fold_calibrations,
        "provenance_dag": dag,
        "logits_payloads": payloads,
        "pre_calibration_verification": pre_calibration_verification,
        "provenance_verification": verification,
        "full_b8_joint_calibration": full_b8_joint_calibration_status(),
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }


__all__ = [
    "A_BOUNDS",
    "B_BOUNDS",
    "EPS",
    "FULL_B8_JOINT_STATUS",
    "ProvenanceDAG",
    "READOUT_B0",
    "READOUT_FIXED",
    "READOUT_JOINT",
    "RHO",
    "SplitFitArtifact",
    "VOTERS",
    "build_deduplicated_anchor_pools",
    "calibrate_logits",
    "canonical_oof_frame",
    "equal_log_pool",
    "fit_joint_ab",
    "fit_temperature_a",
    "full_b8_joint_calibration_status",
    "run_fresh_nested_panel",
    "verify_r10_provenance_dag",
]
