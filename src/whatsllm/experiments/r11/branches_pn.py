"""Optional nested P/N branches; core R11 predictions remain independent."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from whatsllm.experiments.r11.contracts import (
    N_LABELS,
    R11ContractError,
    sha256_file,
)
from whatsllm.experiments.r11.contracts import SPLIT_SHA256
from whatsllm.experiments.r11.model import fit_centered_pca

N_RHO = 0.05
N_A_BOUNDS = (0.10, 1.50)
N_B_BOUNDS = (0.0, 0.25)
DOUBLE_EXCLUSION_PAIRS = tuple(itertools.combinations(range(5), 2))


@dataclass(frozen=True)
class PFeatureProjection:
    mean: np.ndarray
    components: np.ndarray
    rms: float

    def transform(self, values: np.ndarray) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        scores = (x - self.mean) @ self.components.T
        return scores / self.rms


def fit_p_feature_projection(train_features: np.ndarray, query_features: np.ndarray) -> tuple[PFeatureProjection, np.ndarray, np.ndarray]:
    """Fit a centered 2048->296 PCA on fit rows and scale by fit-only global RMS."""
    fit = np.asarray(train_features, dtype=np.float64)
    query = np.asarray(query_features, dtype=np.float64)
    if fit.ndim != 2 or query.ndim != 2 or fit.shape[1] != 2048 or query.shape[1] != 2048:
        raise ValueError("P branch carriers require aligned 2048-D features")
    pca = fit_centered_pca(fit, components=296)
    train_scores = (fit - pca.mean) @ pca.components.T
    rms = float(np.sqrt(np.mean(train_scores**2)))
    if not np.isfinite(rms) or rms <= 0.0:
        raise R11ContractError("P branch fit-only projection RMS is degenerate")
    projection = PFeatureProjection(pca.mean, pca.components, rms)
    return projection, projection.transform(fit), projection.transform(query)


def project_p02_inner_folds(raw_inner_folds: Sequence[Any]) -> tuple[Any, ...]:
    """Give each P02 reliability fit its own fit-only 296-D projection/RMS."""
    from whatsllm.experiments.r10.track_p_coupling import InnerFold

    projected: list[Any] = []
    if len(raw_inner_folds) != 4:
        raise R11ContractError("P02 requires four disjoint, raw-feature inner folds")
    for fold in raw_inner_folds:
        _, train_x, validation_x = fit_p_feature_projection(
            fold.train_features, fold.validation_features
        )
        projected.append(InnerFold(
            train_features=train_x,
            train_labels=fold.train_labels,
            train_sources=fold.train_sources,
            validation_features=validation_x,
            validation_labels=fold.validation_labels,
            validation_prompt_ids=fold.validation_prompt_ids,
            validation_sources=fold.validation_sources,
            outer_fold=fold.outer_fold,
            target_fold=fold.target_fold,
        ))
    return tuple(projected)


def fit_p_branch(
    train_features: np.ndarray,
    query_features: np.ndarray,
    labels: Sequence[Any],
    sources: Sequence[Any],
    prompt_ids: Sequence[Any],
    query_anchor_probabilities: np.ndarray,
    *,
    inner_folds: Sequence[Any],
) -> dict[str, Any]:
    """Use R10 pair fitters/coupler directly for all P controls and P02."""
    from whatsllm.experiments.r10 import track_p_coupling as r10p

    projection, x_train, x_query = fit_p_feature_projection(train_features, query_features)
    anchor = np.asarray(query_anchor_probabilities, dtype=np.float64)
    if anchor.shape != (len(x_query), N_LABELS):
        raise ValueError("P branch outer anchor must align with query rows")
    p00 = r10p.apply_p00(anchor)
    p01_model = r10p.fit_p01(x_train, labels, sources, prompt_ids=prompt_ids, l2=0.10, maxiter=500)
    p01 = r10p.apply_p01(anchor, p01_model, x_query)
    # P02's double-excluded reliability folds are mandatory and its caller has
    # to supply exactly the four disjoint inner folds made inside outer train.
    projected_inner_folds = project_p02_inner_folds(inner_folds)
    p02_model = r10p.fit_p02(
        x_train, labels, sources, prompt_ids, projected_inner_folds,
        expected_inner_prompts=40, maxiter=500,
    )
    p02 = p02_model.predict_outputs(anchor, x_query)
    required = {"R10-P02", "R10-P02_uniform", "R10-P02_mean"}
    if not required.issubset(p02):
        raise R11ContractError("R10 P02 returned an incomplete control roster")
    return {
        "P00": p00,
        "P01": p01,
        "P02_uniform": np.asarray(p02["R10-P02_uniform"], dtype=np.float64),
        "P02_mean": np.asarray(p02["R10-P02_mean"], dtype=np.float64),
        "P02": np.asarray(p02["R10-P02"], dtype=np.float64),
        "projection": projection,
        "p01_model": p01_model,
        "p02_model": p02_model,
    }


def _normalize_probabilities(value: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != N_LABELS or not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError(f"{name} must be a positive finite n by 18 probability matrix")
    sums = array.sum(axis=1, keepdims=True)
    if np.any(sums <= 0):
        raise ValueError(f"{name} rows have zero probability mass")
    return array / sums


def _labels_to_indices(labels: Sequence[Any]) -> np.ndarray:
    from whatsllm.schema import CANONICAL_LABELS

    mapping = {name: index for index, name in enumerate(CANONICAL_LABELS)}
    result = []
    for value in labels:
        if isinstance(value, (int, np.integer)) and 0 <= int(value) < N_LABELS:
            result.append(int(value))
        else:
            try:
                result.append(mapping[str(value)])
            except KeyError as exc:
                raise R11ContractError("N calibration labels are outside canonical order") from exc
    return np.asarray(result, dtype=np.int64)


def _n_objective(parameters: np.ndarray, log_a: np.ndarray, log_c: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    a_value, b_value = map(float, parameters)
    logits = a_value * log_a + b_value * log_c
    normalizer = logsumexp(logits, axis=1)
    rows = np.arange(len(y))
    nll = normalizer - logits[rows, y]
    probabilities = np.exp(logits - normalizer[:, None])
    probabilities[rows, y] -= 1.0
    gradient = np.asarray(
        [np.mean(np.sum(probabilities * log_a, axis=1)) + 2 * N_RHO * (a_value - 1.0),
         np.mean(np.sum(probabilities * log_c, axis=1)) + 2 * N_RHO * b_value],
        dtype=np.float64,
    )
    penalty = N_RHO * ((a_value - 1.0) ** 2 + b_value**2)
    return float(np.mean(nll) + penalty), gradient


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = np.asarray(logits, dtype=np.float64) - logsumexp(logits, axis=1, keepdims=True)
    return np.exp(shifted)


def fit_n_calibrator(
    anchor_probabilities: np.ndarray,
    auxiliary_probabilities: np.ndarray,
    labels: Sequence[Any],
) -> dict[str, Any]:
    """Fit joint bounded (A,B), matched B=0, and fixed (1,0) controls."""
    a = _normalize_probabilities(anchor_probabilities, "N anchor")
    c = _normalize_probabilities(auxiliary_probabilities, "N auxiliary")
    y = _labels_to_indices(labels)
    if a.shape != c.shape or len(a) != len(y) or len(y) != 720:
        raise ValueError("Nested N fit requires 720 aligned double-excluded rows")
    log_a, log_c = np.log(a), np.log(c)
    joint = minimize(
        lambda values: _n_objective(values, log_a, log_c, y),
        np.asarray([1.0, 0.0], dtype=np.float64), method="L-BFGS-B", jac=True,
        bounds=(N_A_BOUNDS, N_B_BOUNDS),
        options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-12, "maxls": 50},
    )
    fixed_a = 1.0
    fixed_b = 0.0
    fixed_scores = _softmax(fixed_a * log_a + fixed_b * log_c)

    def temperature_objective(value: np.ndarray) -> tuple[float, np.ndarray]:
        objective, gradient = _n_objective(np.asarray([float(value[0]), 0.0]), log_a, log_c, y)
        return objective, gradient[:1]

    one_d = minimize(
        temperature_objective,
        np.asarray([1.0]), method="L-BFGS-B", jac=True,
        bounds=(N_A_BOUNDS,), options={"maxiter": 500, "ftol": 1e-14, "gtol": 1e-12},
    )
    if not joint.success or not one_d.success:
        raise RuntimeError("Nested N calibration did not converge within its frozen bounds")
    joint_params = np.asarray(joint.x, dtype=np.float64)
    temp_params = np.asarray([float(one_d.x[0]), 0.0], dtype=np.float64)
    return {
        "fixed": {"A": fixed_a, "B": fixed_b, "probabilities": fixed_scores},
        "temperature": {"A": float(temp_params[0]), "B": 0.0,
                        "probabilities": _softmax(temp_params[0] * log_a)},
        "joint": {"A": float(joint_params[0]), "B": float(joint_params[1]),
                  "rho": N_RHO, "objective": float(joint.fun),
                  "probabilities": _softmax(joint_params[0] * log_a + joint_params[1] * log_c),
                  "at_A_lower": abs(joint_params[0] - N_A_BOUNDS[0]) <= 1e-8,
                  "at_A_upper": abs(joint_params[0] - N_A_BOUNDS[1]) <= 1e-8,
                  "at_B_lower": abs(joint_params[1] - N_B_BOUNDS[0]) <= 1e-8,
                  "at_B_upper": abs(joint_params[1] - N_B_BOUNDS[1]) <= 1e-8},
    }


def geometric_anchor_and_n_auxiliary(row10_probabilities: np.ndarray, m_probabilities: np.ndarray,
                                     c02_probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from whatsllm.experiments.r10.track_f_fusion import equal_log_pool

    a = equal_log_pool((row10_probabilities, m_probabilities))
    c = _normalize_probabilities(c02_probabilities, "fresh R09-C02")
    if a.shape != c.shape:
        raise ValueError("N Row10/M anchor and C02 auxiliary must align")
    return a, c


def fit_n_nested_fold(
    row10_fit: np.ndarray,
    m_fit: np.ndarray,
    c02_fit: np.ndarray,
    fit_labels: Sequence[Any],
    row10_query: np.ndarray,
    m_query: np.ndarray,
    c02_query: np.ndarray,
) -> dict[str, Any]:
    """Fit on four 180-row double-excluded inner folds and predict the outer slice."""
    anchor_fit, c_fit = geometric_anchor_and_n_auxiliary(row10_fit, m_fit, c02_fit)
    anchor_query, c_query = geometric_anchor_and_n_auxiliary(row10_query, m_query, c02_query)
    calibration = fit_n_calibrator(anchor_fit, c_fit, fit_labels)
    prediction: dict[str, np.ndarray] = {}
    for name in ("fixed", "temperature", "joint"):
        params = calibration[name]
        prediction[name] = _softmax(
            float(params["A"]) * np.log(anchor_query) + float(params["B"]) * np.log(c_query)
        )
    return {"calibration": calibration, "probabilities": prediction,
            "fit_rows": len(fit_labels), "query_rows": len(anchor_query),
            "fit_excludes_outer": True}


def discover_r10_double_excluded_ancestors(project_root: str | Path = ".") -> dict[str, Any]:
    """Read-only presence check; absent or unpinned nested assets cleanly skip N."""
    base = Path(project_root).resolve() / "runs" / "NTL-R10" / "run-003" / "oof"
    expected = {"fresh_R08_Row10_standalone", "fresh_R09-C02"}
    found: dict[str, list[str]] = {}
    unsafe: list[str] = []
    for name in expected:
        root = base / name
        if root.is_symlink():
            unsafe.append(name)
            paths = []
        else:
            all_paths = list(root.rglob("*")) if root.is_dir() else []
            if any(path.is_symlink() for path in all_paths):
                unsafe.append(name)
            paths = sorted(str(path.relative_to(base)) for path in all_paths if path.is_file() and not path.is_symlink())
        found[name] = paths
    missing = [name for name, files in found.items() if not files]
    status = "SKIP_UNSAFE_ANCESTOR" if unsafe else "SKIP_MISSING_ANCESTOR" if missing else "VERIFY_LINEAGE_REQUIRED"
    return {"status": status, "missing": missing, "unsafe": unsafe, "found": found}


def verify_nested_artifact_manifest(
    manifest: Mapping[str, Any], *, expected_excluded_folds: Sequence[int], expected_seed: int,
    artifact_path: str | Path, weights_path: str | Path | None = None,
    expected_weight_sha256: str | None = None,
    expected_fit_ids_sha256: str | None = None, expected_backbone_sha256: Any = None,
    expected_code_sha256: Any = None, expected_config_sha256: Any = None,
    expected_backend: Any = None, expected_parent_sha256: Mapping[str, str] | None = None,
) -> None:
    expected = tuple(sorted(int(value) for value in expected_excluded_folds))
    if tuple(sorted(manifest.get("excluded_folds", ()))) != expected or int(manifest.get("seed", -1)) != int(expected_seed):
        raise R11ContractError("Nested N ancestor uses a different exclusion set or seed")
    if manifest.get("split_sha256") != SPLIT_SHA256:
        raise R11ContractError("Nested N ancestor split digest is not the frozen R06 split")
    path = Path(artifact_path)
    if not path.is_file() or path.is_symlink():
        raise R11ContractError("Nested N ancestor artifact is absent or unsafe")
    if manifest.get("artifact_sha256") != sha256_file(path):
        raise R11ContractError("Nested N ancestor SHA-256 does not match its manifest")
    if weights_path is not None:
        weight_file = Path(weights_path)
        if not weight_file.is_file() or weight_file.is_symlink() or manifest.get("weights_sha256") != sha256_file(weight_file):
            raise R11ContractError("Nested N ancestor weight digest does not match its manifest")
    lineage_fields = ("fit_ids_sha256", "weights_sha256", "backbone_sha256", "code_sha256", "config_sha256", "backend", "parent_sha256")
    if any(manifest.get(key) is None for key in lineage_fields):
        raise R11ContractError("Nested N ancestor lacks fit, weight, code, config, backend or parent lineage")
    fit_digest = str(manifest["fit_ids_sha256"])
    if not re.fullmatch(r"[0-9a-f]{64}", fit_digest) or (expected_fit_ids_sha256 and fit_digest != expected_fit_ids_sha256):
        raise R11ContractError("Nested N ancestor fit-row ID digest differs")
    weight_digest = str(manifest["weights_sha256"])
    if not re.fullmatch(r"[0-9a-f]{64}", weight_digest) or (expected_weight_sha256 and weight_digest != expected_weight_sha256):
        raise R11ContractError("Nested N ancestor weight digest differs")
    comparisons = (("backbone_sha256", expected_backbone_sha256), ("code_sha256", expected_code_sha256),
                   ("config_sha256", expected_config_sha256), ("backend", expected_backend),
                   ("parent_sha256", expected_parent_sha256))
    for name, expected_value in comparisons:
        if expected_value is not None and manifest[name] != expected_value:
            raise R11ContractError(f"Nested N ancestor {name} differs from the pinned parent")
    parent_hashes = manifest["parent_sha256"]
    if not isinstance(parent_hashes, Mapping) or not parent_hashes:
        raise R11ContractError("Nested N ancestor parent hashes are incomplete")
    if any(not re.fullmatch(r"[0-9a-f]{64}", str(value)) for value in parent_hashes.values()):
        raise R11ContractError("Nested N ancestor has an invalid parent digest")


def n_branch_or_skip(project_root: str | Path, **fit_kwargs: Any) -> dict[str, Any]:
    discovery = discover_r10_double_excluded_ancestors(project_root)
    if discovery["status"] in {"SKIP_MISSING_ANCESTOR", "SKIP_UNSAFE_ANCESTOR"}:
        return {"status": "SKIPPED", "reason": "required double-excluded Row10/C02 assets are absent or unsafe", **discovery}
    return {"status": "VERIFY_LINEAGE_REQUIRED", "reason": "assets exist but require per-slice manifest validation before fitting", **discovery}
