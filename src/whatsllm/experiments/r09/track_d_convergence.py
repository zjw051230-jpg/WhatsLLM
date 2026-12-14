"""R09 Track D matched convergence, calibration, and nested panel utilities.

The production fitter uses only caller-supplied, already-admitted feature arrays.
It never opens datasets or starts work at import time.  Training is delegated to
the verified R08 mixer, while the Track D post-mixer operator and all nested
lineage checks are owned here.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from whatsllm.experiments.r08 import bounded, mixer, nested
from whatsllm.experiments.r09 import contracts


SEEDS = (20261207, 20261208)
ARMS = ("R09-D01", "R09-D02", "R09-D03", "R09-D04")
PRIMARY_ARM = "R09-D04"
NO14B_ARM = "R09-D04_no14b"
G_TRACKS = ("A", "C", "D")
_ARM_CONFIG = {
    "R09-D01": ("uniform", False),
    "R09-D02": ("learned", False),
    "R09-D03": ("uniform", True),
    "R09-D04": ("learned", True),
}
_FORBIDDEN_PANEL_IDS = frozenset(("A06", "C05"))
_PANEL_REGISTRIES = {
    "A": frozenset(("A02", "A04", "A05")),
    "C": frozenset(("C02", "C04")),
    "D": frozenset(("D03", "D04")),
    "B": frozenset(("B01", "B02", "B03", "R07-C2")),
}
_PROVENANCE_SCOPES = frozenset((
    "carrier_fit", "nap_operator_fit", "gates_fit", "mlp_fit", "inner_pair_fit",
    "directed_inner_slice", "outer_fit", "outer_prediction", "calibration_fit",
    "pooled_outer_prediction", "panel_selection_fit",
))
_ACTUAL_FIT_SCOPES = frozenset((
    "carrier_fit", "nap_operator_fit", "gates_fit", "mlp_fit", "inner_pair_fit", "outer_fit",
))


def exclusion_pair_code(k: int, j: int) -> int:
    """Return the frozen symmetric pair code for two distinct folds."""
    k, j = int(k), int(j)
    if k not in range(5) or j not in range(5) or k == j:
        raise ValueError("k and j must be distinct folds in 0..4")
    return 5 * min(k, j) + max(k, j) + 1


def seed_schedule(seed: int, code: int) -> dict[str, int]:
    """Resolve the preprocessing, head, and atom-mask streams."""
    return {"preprocessing": int(seed) + int(code), "head": int(seed) + 10 * int(code),
            "atom_mask": int(seed) + 10 * int(code)}


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _is_sha256(value: Any) -> bool:
    text = str(value)
    return len(text) == 64 and all(character in "0123456789abcdef" for character in text)


def _array_sha256(value: Any) -> str:
    array = np.ascontiguousarray(np.asarray(value))
    h = hashlib.sha256()
    h.update(str(array.dtype).encode("ascii"))
    h.update(_canonical_json(list(array.shape)))
    h.update(array.view(np.uint8))
    return h.hexdigest()


def _role(value: Any) -> str:
    text = str(value).strip().casefold().replace("-", "_")
    if text in {"official", "official_train", "official_dev", "dev"}:
        return "official"
    if text == "p1":
        return "p1"
    if text == "p2":
        return "p2"
    return text


def _labels_to_indices(values: Sequence[Any] | np.ndarray) -> np.ndarray:
    labels = np.asarray(values)
    if labels.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    if np.issubdtype(labels.dtype, np.integer):
        result = labels.astype(np.int64, copy=False)
    else:
        try:
            result = np.asarray([contracts.LABEL_TO_IDX[str(value)] for value in labels], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Unknown canonical class label: {exc.args[0]!r}") from exc
    if np.any(result < 0) or np.any(result >= contracts.NUM_CLASSES):
        raise ValueError("labels must use the frozen 18-class order")
    return result


def _log_softmax(logits: Any) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim != 2 or z.shape[1] != contracts.NUM_CLASSES or not np.isfinite(z).all():
        raise ValueError("logits must be finite (N,18) values")
    maximum = np.max(z, axis=1, keepdims=True)
    shifted = z - maximum
    return shifted - np.log(np.sum(np.exp(shifted), axis=1, keepdims=True, dtype=np.float64))


def softmax(logits: Any) -> np.ndarray:
    return np.exp(_log_softmax(logits))


@dataclass(frozen=True)
class WholeSoftNAP:
    """A fitted affine whole-NAP frame in the concatenated 1024-D carrier."""

    U: np.ndarray
    a: np.ndarray
    mu: np.ndarray
    fit_carrier_sha256: str = ""
    fit_ids: tuple[str, ...] = ()
    scatter: Any = field(default=None, repr=False, compare=False)
    r08_operator: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        U = np.asarray(self.U, dtype=np.float64)
        a = np.asarray(self.a, dtype=np.float64)
        mu = np.asarray(self.mu, dtype=np.float64)
        if mu.ndim != 1 or U.ndim != 2 or U.shape[0] != len(mu) or a.shape != (U.shape[1],):
            raise ValueError("NAP parameters must have compatible (D,r), (r,), (D,) shapes")
        if not all(np.isfinite(value).all() for value in (U, a, mu)):
            raise ValueError("NAP parameters must be finite")
        if np.any(a < 0.0) or np.any(a > 0.75 + 1e-12):
            raise ValueError("whole_soft_nap gains must lie in [0,.75]")
        if U.shape[1] and np.linalg.norm(U.T @ U - np.eye(U.shape[1]), ord=2) > 1e-8:
            raise ValueError("NAP directions must be orthonormal")
        eigenvalues = np.concatenate((np.ones(max(0, len(mu) - len(a))), 1.0 - a))
        if np.any(eigenvalues < 0.25 - 1e-10) or np.any(eigenvalues > 1.0 + 1e-10):
            raise ValueError("whole_soft_nap spectrum must stay in [.25,1]")
        object.__setattr__(self, "U", U.copy())
        object.__setattr__(self, "a", a.copy())
        object.__setattr__(self, "mu", mu.copy())

    @property
    def dimension(self) -> int:
        return int(len(self.mu))

    @property
    def spectrum(self) -> np.ndarray:
        return np.sort(np.concatenate((np.ones(self.dimension - len(self.a)), 1.0 - self.a)))

    def apply_numpy(self, values: Any) -> np.ndarray:
        x = np.asarray(values, dtype=np.float64)
        if x.shape[-1] != self.dimension or not np.isfinite(x).all():
            raise ValueError(f"NAP input must be finite with final width {self.dimension}")
        h = x - self.mu
        if len(self.a) == 0:
            return x.copy()
        return self.mu + h - ((h @ self.U) * self.a) @ self.U.T


class _TorchWholeSoftNAP(nn.Module):
    def __init__(self, operator: WholeSoftNAP) -> None:
        super().__init__()
        self.register_buffer("mu", torch.as_tensor(operator.mu, dtype=torch.float32))
        self.register_buffer("U", torch.as_tensor(operator.U, dtype=torch.float32))
        self.register_buffer("a", torch.as_tensor(operator.a, dtype=torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if values.ndim != 2 or values.shape[1] != self.mu.numel():
            raise ValueError("whole_soft_nap expects a (N,D) carrier")
        mu = self.mu.to(device=values.device, dtype=values.dtype)
        U = self.U.to(device=values.device, dtype=values.dtype)
        a = self.a.to(device=values.device, dtype=values.dtype)
        h = values - mu
        if not a.numel():
            return values
        return mu + h - ((h @ U) * a) @ U.T


def apply_whole_soft_nap(operator: WholeSoftNAP, values: Any) -> np.ndarray:
    """Apply the affine transform without any post-transform renormalization."""
    if not isinstance(operator, WholeSoftNAP):
        raise TypeError("operator must be WholeSoftNAP")
    return operator.apply_numpy(values)


def fit_whole_soft_nap_from_complete_tensor(
    prompt_tensor: Any, prompt_sources: Sequence[str], *, prompt_keys: Sequence[str] | None = None,
    fit_ids: Sequence[str] = (),
) -> WholeSoftNAP:
    """Fit the verified R08 whole-NAP recipe from complete uniform carrier groups.

    This lower-level helper is dimension agnostic for small mathematical tests.
    Production Track D obtains its tensor from R08's 1024-D uniform carrier.
    """
    tensor = np.asarray(prompt_tensor, dtype=np.float64)
    scatter = bounded._compute_scatter_moments(
        tensor, prompt_sources, eta_source=0.0, prompt_keys=prompt_keys,
    )
    fitted = bounded.fit_bounded_operator(scatter, arm="10")
    return WholeSoftNAP(fitted.U, fitted.a, fitted.mu,
                        fit_carrier_sha256=_array_sha256(tensor), fit_ids=tuple(sorted(map(str, fit_ids))),
                        scatter=scatter, r08_operator=fitted)


def fit_whole_soft_nap_from_uniform_carrier(
    carrier_vectors: Any, labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray, row_pools: Sequence[Any] | np.ndarray, *,
    official_train_indices: Sequence[int] | np.ndarray, p1_indices: Sequence[int] | np.ndarray,
    fit_ids: Sequence[Any] = (),
) -> WholeSoftNAP:
    """Fit NAP from complete Official+P1 groups; P2 is not an input to this API."""
    vectors = np.asarray(carrier_vectors)
    if vectors.ndim != 2 or vectors.shape[1] != 1024 or not np.isfinite(vectors).all():
        raise ValueError("production uniform carrier must be finite (N,1024)")
    y = np.asarray(labels, dtype=object)
    prompts = np.asarray(prompt_keys, dtype=object)
    pools = np.asarray(row_pools, dtype=object)
    if any(value.ndim != 1 or len(value) != len(vectors) for value in (y, prompts, pools)):
        raise ValueError("carrier metadata must align with carrier rows")
    official = np.asarray(official_train_indices, dtype=np.int64)
    p1 = np.asarray(p1_indices, dtype=np.int64)
    if len(set(official.tolist())) != len(official) or len(set(p1.tolist())) != len(p1):
        raise ValueError("carrier fit indices must be unique")
    fit_rows = np.concatenate((official, p1))
    if set(official) & set(p1) or np.any(fit_rows < 0) or np.any(fit_rows >= len(vectors)):
        raise ValueError("carrier fit partitions overlap or are out of bounds")
    local_roles = np.asarray([_role(value) for value in pools[fit_rows]], dtype=object)
    local_official = np.flatnonzero(local_roles == "official")
    local_p1 = np.flatnonzero(local_roles == "p1")
    if len(local_official) != len(official) or len(local_p1) != len(p1):
        raise ValueError("Official/P1 carrier indices disagree with row_pools")
    tensor, keys, sources = bounded.build_complete_prompt_tensor(
        vectors[fit_rows], y[fit_rows], prompts[fit_rows], local_roles,
        official_train_indices=local_official, p1_indices=local_p1,
    )
    return fit_whole_soft_nap_from_complete_tensor(tensor, sources, prompt_keys=keys, fit_ids=fit_ids)


def pool_fixed_b8_overlay(
    b8_member_probabilities: Any, d04_logits: Any, *, inverse_temperature: float = 1.0,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Geometrically pool eight frozen B8 members and one fresh D04 voter."""
    members = np.asarray(b8_member_probabilities, dtype=np.float64)
    z = np.asarray(d04_logits, dtype=np.float64)
    if members.ndim != 3 or members.shape[1:] != (8, contracts.NUM_CLASSES):
        raise ValueError("B8 members must have shape (N,8,18)")
    if z.shape != (len(members), contracts.NUM_CLASSES) or not np.isfinite(members).all():
        raise ValueError("D04 logits must be finite and aligned with B8 rows")
    if np.any(members < 0.0) or np.any(members.sum(axis=2) <= 0.0):
        raise ValueError("B8 member probabilities must be nonnegative with positive row mass")
    if not math.isfinite(float(epsilon)) or epsilon <= 0.0:
        raise ValueError("epsilon must be positive and finite")
    u = float(inverse_temperature)
    if not math.isfinite(u) or not 0.2 <= u <= 4.0:
        raise ValueError("inverse_temperature must lie in [0.2,4.0]")
    members = members / members.sum(axis=2, keepdims=True, dtype=np.float64)
    members = np.maximum(members, float(epsilon))
    members /= members.sum(axis=2, keepdims=True, dtype=np.float64)
    pooled_log = np.log(members).sum(axis=1, dtype=np.float64) + u * z
    return softmax(pooled_log / 9.0)


def factorial_contrasts(scores: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    """Compute all four simple effects and the D×NAP difference-in-differences."""
    required = set(ARMS)
    if set(scores) != required:
        raise ValueError("scores must contain exactly R09-D01 through R09-D04")
    output: dict[str, float] = {}
    for metric in ("hits", "log_loss"):
        if any(metric not in scores[arm] for arm in ARMS):
            raise ValueError(f"Every arm needs {metric}")
        d01, d02, d03, d04 = (float(scores[arm][metric]) for arm in ARMS)
        output[f"{metric}:nap_uniform_D03-D01"] = d03 - d01
        output[f"{metric}:nap_learned_D04-D02"] = d04 - d02
        output[f"{metric}:mixer_raw_D02-D01"] = d02 - d01
        output[f"{metric}:mixer_nap_D04-D03"] = d04 - d03
        output[f"{metric}:difference_in_differences"] = (d04 - d02) - (d03 - d01)
    return output


def _prompt_metrics(logits: Any, labels: Any) -> dict[str, float]:
    z = np.asarray(logits, dtype=np.float64)
    y = _labels_to_indices(labels)
    if z.shape != (len(y), contracts.NUM_CLASSES):
        raise ValueError("logits and labels do not align")
    lp = _log_softmax(z)
    return {"hits": float(np.sum(np.argmax(z, axis=1) == y)),
            "log_loss": float(-lp[np.arange(len(y)), y].mean(dtype=np.float64))}


def _oof_dataframe(
    row_ids: Sequence[Any], logits: Any, labels: Any, folds: Any, *, probabilities: Any | None = None,
) -> pd.DataFrame:
    ids = np.asarray([str(value) for value in row_ids], dtype=object)
    z = np.asarray(logits, dtype=np.float64)
    y = _labels_to_indices(labels)
    fold_values = np.asarray(folds, dtype=np.int64)
    if (ids.ndim != 1 or z.shape != (len(ids), contracts.NUM_CLASSES) or len(y) != len(ids)
            or fold_values.shape != (len(ids),) or len(set(ids.tolist())) != len(ids)
            or not np.isfinite(z).all()):
        raise ValueError("OOF dataframe inputs must contain aligned unique IDs, labels, folds, and logits")
    p = softmax(z) if probabilities is None else np.asarray(probabilities, dtype=np.float64)
    if (p.shape != z.shape or not np.isfinite(p).all() or np.any(p < 0.0)
            or not np.allclose(p.sum(axis=1), 1.0, atol=1e-8)):
        raise ValueError("OOF probabilities must be finite normalized 18-class rows")
    order = np.argsort(ids.astype(str), kind="stable")
    ids, z, y, fold_values, p = ids[order], z[order], y[order], fold_values[order], p[order]
    frame_data: dict[str, Any] = {
        "id": ids.astype(str),
        "label": [contracts.LABELS[int(value)] for value in y],
        "fold": fold_values,
    }
    for index, label in enumerate(contracts.LABELS):
        frame_data[f"prob_{label}"] = p[:, index]
    for index in range(contracts.NUM_CLASSES):
        frame_data[f"prob_{index}"] = p[:, index]
        frame_data[f"logit_{index}"] = z[:, index]
    frame_data["scope_tag"] = contracts.SCOPE_TAG
    frame_data["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
    return pd.DataFrame(frame_data)


def _check_callbacks(contention_monitor: Any | None, stop_check: Callable[[], Any] | None) -> None:
    mixer._check_contention(contention_monitor, force=True)
    mixer._check_stop(stop_check)


def matched_initialization_digest(
    head_seed: int, *, gate_mode: str, backbones: Sequence[str] | None = None,
) -> str:
    """Hash initial readout weights generated by the frozen R08 constructor."""
    roster = tuple(backbones or contracts.BACKBONE_ORDER)
    if gate_mode not in {"uniform", "learned"}:
        raise ValueError("gate_mode must be uniform or learned")
    torch.manual_seed(int(head_seed))
    model = mixer.MixerReadoutModel(
        mixer.LayerwiseStyleMixer(roster, representation="all_depths_diffs", gate_mode=gate_mode)
    )
    state = {key: value.detach().cpu().numpy() for key, value in model.state_dict().items()
             if not key.startswith("mixer.gate_logits.")}
    return nested._hash_value(state)


def verify_zero_gate_parity(
    uniform_model: mixer.MixerReadoutModel, learned_model: mixer.MixerReadoutModel,
    atoms_by_backbone: Mapping[str, Any], atom_masks: Mapping[str, Any], *,
    operator_fn: Callable[[torch.Tensor], torch.Tensor] | None = None, seed: int = 20261207,
) -> float:
    """Verify learned zero logits reproduce uniform outputs under fixed masks."""
    if uniform_model.mixer.gate_mode != "uniform" or learned_model.mixer.gate_mode != "learned":
        raise ValueError("parity requires one uniform and one learned mixer")
    if tuple(uniform_model.mixer.backbones) != tuple(learned_model.mixer.backbones):
        raise ValueError("matched parity models must use the same backbone order")
    for gate_logits in learned_model.mixer.gate_logits.values():
        if not torch.allclose(gate_logits.detach(), torch.zeros_like(gate_logits), atol=0.0, rtol=0.0):
            raise ValueError("zero-gate parity requires every learned gate logit to equal zero")
    uniform_training, learned_training = uniform_model.training, learned_model.training
    try:
        uniform_model.train()
        learned_model.train()
        torch.manual_seed(int(seed))
        with torch.no_grad():
            uniform_logits, _ = uniform_model(atoms_by_backbone, atom_masks=atom_masks, operator_fn=operator_fn)
        torch.manual_seed(int(seed))
        with torch.no_grad():
            learned_logits, _ = learned_model(atoms_by_backbone, atom_masks=atom_masks, operator_fn=operator_fn)
        difference = float(torch.max(torch.abs(uniform_logits - learned_logits)).detach().cpu())
        if difference > 1e-6:
            raise AssertionError(f"zero-gate output parity failed: {difference} > 1e-6")
        return difference
    finally:
        uniform_model.train(uniform_training)
        learned_model.train(learned_training)


def _sorted_by_id(indices: Sequence[int] | np.ndarray, row_ids: np.ndarray) -> np.ndarray:
    values = np.asarray(indices, dtype=np.int64)
    return np.asarray(sorted(values.tolist(), key=lambda index: str(row_ids[index])), dtype=np.int64)


def _prepare_uniform_nap(
    raw_by_backbone: Mapping[str, Any], labels: np.ndarray, prompt_keys: np.ndarray,
    row_pools: np.ndarray, row_ids: np.ndarray, official_fit: np.ndarray,
    p1_indices: np.ndarray, p2_indices: np.ndarray, excluded_indices: np.ndarray,
    *, prep_seed: int, backbones: Sequence[str], contention_monitor: Any | None,
    stop_check: Callable[[], Any] | None,
) -> tuple[WholeSoftNAP, mixer.MixerCarrier, np.ndarray]:
    _check_callbacks(contention_monitor, stop_check)
    official_fit = _sorted_by_id(official_fit, row_ids)
    p1_indices = _sorted_by_id(p1_indices, row_ids)
    p2_indices = _sorted_by_id(p2_indices, row_ids)
    excluded_indices = _sorted_by_id(excluded_indices, row_ids)
    carrier = mixer.fit_mixer_carrier(
        raw_by_backbone, official_fit, p1_indices, p2_indices=p2_indices,
        excluded_fold_indices=excluded_indices, row_pools=row_pools,
        backbones=backbones, representation="all_depths_diffs", prep_seed=prep_seed,
    )
    _check_callbacks(contention_monitor, stop_check)
    carrier_fit_rows = np.concatenate((official_fit, p1_indices))
    fit_atoms = mixer.transform_mixer_atoms(carrier, raw_by_backbone, carrier_fit_rows)
    uniform_fit = mixer.compose_uniform_carrier(fit_atoms).astype(np.float64)
    local_roles = np.asarray([_role(value) for value in row_pools[carrier_fit_rows]], dtype=object)
    local_official = np.flatnonzero(local_roles == "official")
    local_p1 = np.flatnonzero(local_roles == "p1")
    nap = fit_whole_soft_nap_from_uniform_carrier(
        uniform_fit, labels[carrier_fit_rows], prompt_keys[carrier_fit_rows], local_roles,
        official_train_indices=local_official, p1_indices=local_p1,
        fit_ids=row_ids[carrier_fit_rows],
    )
    _check_callbacks(contention_monitor, stop_check)
    return nap, carrier, uniform_fit


def _fit_r08_split(
    raw_by_backbone: Mapping[str, Any], labels: np.ndarray, prompt_keys: np.ndarray,
    source_groups: np.ndarray, row_pools: np.ndarray, row_ids: np.ndarray,
    official_fit: np.ndarray, p1_indices: np.ndarray, p2_indices: np.ndarray,
    validation_indices: np.ndarray, excluded_indices: np.ndarray, *,
    seed: int, code: int, arm: str, backbones: Sequence[str], nap: WholeSoftNAP | None,
    excluded_folds: Sequence[int], voter_arm: str | None = None,
    epochs: int, device: str, contention_monitor: Any | None,
    stop_check: Callable[[], Any] | None, fold: int | None,
) -> dict[str, Any]:
    gate_mode, use_nap = _ARM_CONFIG[arm]
    schedule = seed_schedule(seed, code)
    fit_indices = _sorted_by_id(official_fit, row_ids)
    p1_indices = _sorted_by_id(p1_indices, row_ids)
    p2_indices = _sorted_by_id(p2_indices, row_ids)
    validation_indices = np.asarray(validation_indices, dtype=np.int64)
    excluded_indices = _sorted_by_id(excluded_indices, row_ids)
    op_fn = _TorchWholeSoftNAP(nap).to(device) if use_nap and nap is not None else None
    if use_nap and nap is None:
        raise ValueError("A whole_soft_nap arm requires its split-shared operator")
    _check_callbacks(contention_monitor, stop_check)
    result = mixer.fit_predict_mixer_split(
        raw_by_backbone, labels, prompt_keys, source_groups,
        official_train_indices=fit_indices, p1_indices=p1_indices, p2_indices=p2_indices,
        validation_indices=validation_indices, excluded_fold_indices=excluded_indices,
        row_pools=row_pools, backbones=backbones, representation="all_depths_diffs",
        gate_mode=gate_mode, prep_seed=schedule["preprocessing"],
        head_seed=schedule["head"], mask_seed=schedule["atom_mask"],
        epochs=epochs, batch_size=144, learning_rate=0.0015, weight_decay=0.02,
        atom_dropout=0.10, device=device, operator_fn=op_fn, fold=fold,
        contention_monitor=contention_monitor, stop_check=stop_check,
    )
    _check_callbacks(contention_monitor, stop_check)
    result["arm"] = arm
    result["seed_schedule"] = schedule
    result["whole_soft_nap"] = nap if use_nap else None
    model_state = {key: value.detach().cpu().numpy() for key, value in result["model"].state_dict().items()}
    result["fit_artifacts"] = {
        "producer": "r08.fit_predict_mixer_split",
        "carrier_sha256": bounded._carrier_fit_sha256(result["carrier"]),
        "gates_sha256": nested._hash_value({
            name: values.detach().cpu().numpy() for name, values in result["model"].mixer.gates().items()
        }),
        "mlp_sha256": nested._hash_value({
            key: value for key, value in model_state.items() if not key.startswith("mixer.gate_logits.")
        }),
        "model_sha256": nested._hash_value(model_state),
    }
    if use_nap:
        if nap is None:
            raise ValueError("NAP fitter result is missing its shared fitted operator")
        result["fit_artifacts"]["nap_operator_sha256"] = nested._hash_value({
            "U": nap.U, "a": nap.a, "mu": nap.mu, "fit_carrier_sha256": nap.fit_carrier_sha256,
        })
    carrier_rows = np.concatenate((fit_indices, p1_indices))
    full_rows = np.concatenate((fit_indices, p1_indices, p2_indices))
    actual_arm = arm if voter_arm is None else voter_arm
    result["fit_provenance_dag"] = _build_fit_provenance_dag(
        voter=f"{actual_arm}_s{seed}",
        carrier_voter=f"Dshared_{'3b' if len(backbones) == 3 else '4b'}_s{seed}",
        excluded_folds=excluded_folds, seed=seed, code=code,
        fit_ids=row_ids[full_rows], fit_prompts=prompt_keys[full_rows],
        carrier_fit_ids=row_ids[carrier_rows], carrier_fit_prompts=prompt_keys[carrier_rows],
        p1_ids=row_ids[p1_indices], p2_ids=row_ids[p2_indices],
        fit_artifacts=result["fit_artifacts"], nap_operator=nap if use_nap else None,
    )
    return result


@dataclass
class ProvenanceDAG(nested.ProvenanceDAG):
    """R09 extension of the verified R08 provenance container."""

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": "ntl_r09_nested_provenance_v1",
                "nodes": self.nodes, "directed_slices": self.directed_slices}


def _add_provenance_node(
    dag: ProvenanceDAG, *, voter: str, scope: str, excluded: Sequence[int],
    target: int | None, fit_ids: Sequence[Any], fit_prompts: Sequence[Any],
    pred_ids: Sequence[Any], pred_prompts: Sequence[Any], seed: int,
    parents: Sequence[str] = (), payload: Any = None, metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return dag.add_node(
        voter=voter, scope_kind=scope, excluded_folds=excluded, target_fold=target,
        fit_ids=fit_ids, fit_prompts=fit_prompts, pred_ids=pred_ids, pred_prompts=pred_prompts,
        fit_folds=sorted(set(range(5)) - set(map(int, excluded))), seed=int(seed),
        parent_digests=parents, artifact_payload=payload if payload is not None else {},
        metadata=dict(metadata or {}),
    )


def verify_r09_provenance_dag(
    dag: ProvenanceDAG | Mapping[str, Any],
    outer_fold_ids_by_fold: Mapping[int, Sequence[Any]], *,
    voters: Sequence[str] | None = None,
    external_fit_ids: Sequence[Any] | Mapping[str, Sequence[Any]] = (),
) -> bool:
    """Fail closed on incomplete pair coverage, contaminated ancestors, or bad IDs."""
    graph = dag.to_dict() if isinstance(dag, nested.ProvenanceDAG) else dict(dag)
    nodes, slices = graph.get("nodes"), graph.get("directed_slices")
    if not isinstance(nodes, list) or not isinstance(slices, list):
        raise ValueError("DAG requires nodes and directed_slices lists")
    if set(map(int, outer_fold_ids_by_fold)) != set(range(5)):
        raise ValueError("authoritative fold IDs must cover 0..4")
    fold_ids = {int(k): [str(value) for value in values] for k, values in outer_fold_ids_by_fold.items()}
    if any(len(values) != len(set(values)) for values in fold_ids.values()):
        raise ValueError("authoritative fold IDs contain duplicates")
    all_official = [value for values in fold_ids.values() for value in values]
    if len(all_official) != len(set(all_official)):
        raise ValueError("authoritative fold IDs overlap")
    external_values = (list(value for values in external_fit_ids.values() for value in values)
                       if isinstance(external_fit_ids, Mapping) else list(external_fit_ids))
    ext_ids = set(map(str, external_values))
    if ext_ids & set(all_official) or len(ext_ids) != len(external_values):
        raise ValueError("external fit IDs overlap Official IDs or contain duplicates")
    by_digest: dict[str, dict[str, Any]] = {}
    by_key: set[str] = set()
    directed: dict[tuple[int, int, str], dict[str, Any]] = {}
    pair_nodes: dict[tuple[int, int, str], dict[str, Any]] = {}
    required_fields = {
        "artifact_key", "artifact_sha256", "fit_ids_sha256", "fit_prompts_sha256",
        "pred_ids_sha256", "pred_prompts_sha256", "fit_folds", "excluded_folds", "seed",
        "parent_digests", "voter", "scope_kind", "target_fold", "fit_ids", "fit_prompts",
        "pred_ids", "pred_prompts", "metadata",
    }
    for raw in nodes:
        if not isinstance(raw, Mapping) or required_fields - set(raw):
            raise ValueError("Provenance node is malformed or incomplete")
        node = dict(raw)
        key, digest = str(node["artifact_key"]), str(node["artifact_sha256"])
        if key in by_key or digest in by_digest or len(digest) != 64:
            raise ValueError("Duplicate provenance key/digest or invalid digest")
        if any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("Invalid provenance digest encoding")
        by_key.add(key)
        for name in ("fit_ids", "fit_prompts", "pred_ids", "pred_prompts", "fit_folds", "excluded_folds", "parent_digests"):
            if not isinstance(node[name], list):
                raise ValueError(f"{name} must be a list")
        excluded = node["excluded_folds"]
        if excluded not in ([value] for value in range(5)) and not (
            len(excluded) == 2 and excluded == sorted(set(excluded))
            and all(value in range(5) for value in excluded)
        ):
            raise ValueError("invalid excluded-fold scope")
        scope = str(node["scope_kind"])
        if scope not in _PROVENANCE_SCOPES:
            raise ValueError("unknown provenance artifact role")
        if not isinstance(node["metadata"], Mapping):
            raise ValueError("provenance metadata must be a mapping")
        if scope in _ACTUAL_FIT_SCOPES:
            if (not _is_sha256(node["metadata"].get("fit_artifact_sha256", ""))
                    or not str(node["metadata"].get("fit_producer", "")).strip()):
                raise ValueError("fitted lineage must carry its actual fitter artifact digest and producer")
        if "global_oof" in scope.casefold() or "outer_oof" in scope.casefold():
            raise ValueError("global OOF nodes are forbidden in nested ancestry")
        source_scope = str(node["metadata"].get("source_scope", "")).casefold()
        if "global_oof" in source_scope or "outer_oof" in source_scope:
            raise ValueError("global OOF sources are forbidden in nested ancestry")
        if scope in {"inner_pair_fit", "directed_inner_slice"} and len(excluded) != 2:
            raise ValueError("inner nodes must exclude exactly two folds")
        if scope in {"outer_fit", "outer_prediction", "calibration_fit", "pooled_outer_prediction"} and len(excluded) != 1:
            raise ValueError("outer nodes must exclude exactly one fold")
        if node["fit_ids"] != sorted(map(str, node["fit_ids"])) or len(node["fit_ids"]) != len(set(node["fit_ids"])):
            raise ValueError("fit IDs must be unique canonical sorted strings")
        if node["pred_ids"] != sorted(map(str, node["pred_ids"])) or len(node["pred_ids"]) != len(set(node["pred_ids"])):
            raise ValueError("prediction IDs must be unique canonical sorted strings")
        if node["fit_prompts"] != sorted(set(map(str, node["fit_prompts"]))) or node["pred_prompts"] != sorted(set(map(str, node["pred_prompts"]))):
            raise ValueError("prompt identities must be canonical sorted unique strings")
        if node["parent_digests"] != sorted(set(node["parent_digests"])):
            raise ValueError("parent digests must be canonical sorted unique values")
        if node["fit_ids_sha256"] != nested._hash_ids(node["fit_ids"]):
            raise ValueError("fit ID digest mismatch")
        if node["pred_ids_sha256"] != nested._hash_ids(node["pred_ids"]):
            raise ValueError("prediction ID digest mismatch")
        if node["fit_prompts_sha256"] != nested._hash_ids(node["fit_prompts"], unique=True):
            raise ValueError("fit prompt digest mismatch")
        if node["pred_prompts_sha256"] != nested._hash_ids(node["pred_prompts"], unique=True):
            raise ValueError("prediction prompt digest mismatch")
        expected_folds = sorted(set(range(5)) - set(excluded))
        if node["fit_folds"] != expected_folds:
            raise ValueError("fit_folds contradict authoritative exclusions")
        expected_key = nested._artifact_key(str(node["voter"]), scope, excluded, node["target_fold"])
        if str(node["artifact_key"]) != expected_key:
            raise ValueError("artifact key does not match role and fold scope")
        excluded_ids = {row_id for fold in excluded for row_id in fold_ids[int(fold)]}
        official_fit = set(node["fit_ids"]) & set(all_official)
        expected_official_fit = set(all_official) - excluded_ids
        if official_fit != expected_official_fit:
            raise ValueError("fit set does not match authoritative excluded-ID set")
        if excluded_ids & set(node["fit_ids"]):
            raise ValueError("excluded Official IDs appear in a fit node")
        if not set(node["fit_ids"]) - set(all_official) <= ext_ids:
            raise ValueError("fit node contains an unregistered external ID")
        expected_external = node["metadata"].get("expected_external_ids")
        if expected_external is not None:
            expected_external = set(map(str, expected_external))
            observed_external = set(node["fit_ids"]) - set(all_official)
            if observed_external != expected_external:
                raise ValueError("fit node has the wrong registered external fit set")
        if scope in {"inner_pair_fit", "outer_fit", "calibration_fit"} and node["target_fold"] is not None:
            raise ValueError("fit node cannot declare a target fold")
        if scope in {"inner_pair_fit", "outer_fit"} and not node["parent_digests"]:
            raise ValueError("fitted voter node must link its fitted ancestors")
        if scope in {"directed_inner_slice", "outer_prediction", "pooled_outer_prediction"} and node["target_fold"] is None:
            raise ValueError("prediction node needs a target fold")
        if any(not isinstance(parent, str) for parent in node["parent_digests"]):
            raise ValueError("invalid parent digest")
        by_digest[digest] = node
        if scope == "directed_inner_slice":
            metadata = node["metadata"]
            outer, target = int(metadata.get("outer_fold", -1)), int(node["target_fold"])
            if (outer not in range(5) or target not in range(5) or outer == target
                    or excluded != sorted((outer, target))
                    or int(metadata.get("pair_code", -1)) != exclusion_pair_code(outer, target)):
                raise ValueError("directed slice has invalid pair scope")
            forbidden_scope = str(metadata.get("source_scope", "" )).casefold()
            if "global_oof" in forbidden_scope or "outer_oof" in forbidden_scope or forbidden_scope == "outer_prediction":
                raise ValueError("global OOF cannot supply an inner slice")
            logit_digest = str(metadata.get("logits_sha256", ""))
            if len(logit_digest) != 64 or any(character not in "0123456789abcdef" for character in logit_digest):
                raise ValueError("directed slice must carry a canonical FP64 logit digest")
            if "logits" in metadata and nested.canonical_logits_sha256(metadata["logits"]) != logit_digest:
                raise ValueError("directed slice canonical logit digest mismatch")
            key_tuple = (outer, target, str(node["voter"]))
            if key_tuple in directed:
                raise ValueError("duplicate directed voter slice")
            directed[key_tuple] = node
        elif scope == "inner_pair_fit":
            metadata = node["metadata"]
            pair = tuple(map(int, excluded))
            if int(metadata.get("pair_code", -1)) != exclusion_pair_code(*pair):
                raise ValueError("pair fit has wrong code")
            k = (pair[0], pair[1], str(node["voter"]))
            if k in pair_nodes:
                raise ValueError("duplicate symmetric pair fit")
            pair_nodes[k] = node

    for digest, node in by_digest.items():
        for parent in node["parent_digests"]:
            if parent not in by_digest:
                raise ValueError("missing provenance parent")
    visiting: set[str] = set()
    ancestors_cache: dict[str, list[dict[str, Any]]] = {}

    def ancestors(digest: str) -> list[dict[str, Any]]:
        if digest in visiting:
            raise ValueError("provenance graph contains a cycle")
        if digest in ancestors_cache:
            return ancestors_cache[digest]
        visiting.add(digest)
        values: list[dict[str, Any]] = []
        for parent in by_digest[digest]["parent_digests"]:
            parent_node = by_digest[parent]
            values.append(parent_node)
            values.extend(ancestors(parent))
        visiting.discard(digest)
        ancestors_cache[digest] = values
        return values

    for digest, node in by_digest.items():
        lineage = [node, *ancestors(digest)]
        excluded_ids = {row_id for fold in node["excluded_folds"] for row_id in fold_ids[int(fold)]}
        for ancestor in lineage:
            if "global_oof" in str(ancestor["scope_kind"]).casefold() or "outer_oof" in str(ancestor["scope_kind"]).casefold():
                raise ValueError("global OOF ancestor is forbidden")
            if node["scope_kind"] == "directed_inner_slice" and str(ancestor["scope_kind"]) in {
                "outer_prediction", "pooled_outer_prediction",
            }:
                raise ValueError("outer predictions cannot be sliced into inner OOF")
            if excluded_ids & set(ancestor["fit_ids"]):
                raise ValueError("contaminated transitive ancestor")
    voter_names = tuple(sorted(set(voters or (key[2] for key in directed))))
    expected_slices = {(k, j, voter) for k in range(5) for j in range(5) if k != j for voter in voter_names}
    if set(directed) != expected_slices:
        raise ValueError("DAG must include 20 directed slices for every declared voter")
    expected_pairs = {(lo, hi, voter) for lo in range(5) for hi in range(lo + 1, 5) for voter in voter_names}
    if set(pair_nodes) != expected_pairs:
        raise ValueError("DAG must include ten symmetric pair fits for every declared voter")
    for (outer, target, voter), slice_node in directed.items():
        pair_key = (min(outer, target), max(outer, target), voter)
        pair_fit = pair_nodes.get(pair_key)
        direct_pair_parents = [by_digest[parent] for parent in slice_node["parent_digests"]
                               if by_digest[parent]["scope_kind"] == "inner_pair_fit"]
        if (pair_fit is None or pair_fit["artifact_sha256"] not in slice_node["parent_digests"]
                or len(direct_pair_parents) != 1 or direct_pair_parents[0]["artifact_sha256"] != pair_fit["artifact_sha256"]):
            raise ValueError("directed slice does not point to its symmetric pair fit")
        if set(slice_node["pred_ids"]) != set(fold_ids[target]):
            raise ValueError("directed slice scores the wrong target IDs")
        if slice_node["metadata"].get("fit_set_sha256") not in (None, _array_sha256(np.asarray(pair_fit["fit_ids"], dtype="U"))):
            raise ValueError("directed slice fit-set digest does not match parent")
    outer_fits: dict[tuple[int, str], dict[str, Any]] = {}
    outer_predictions: dict[tuple[int, str], dict[str, Any]] = {}
    for node in nodes:
        scope = str(node["scope_kind"])
        if scope == "outer_fit":
            fold = int(node["metadata"].get("outer_fold", -1))
            key = (fold, str(node["voter"]))
            if fold not in range(5) or key in outer_fits or node["excluded_folds"] != [fold]:
                raise ValueError("invalid or duplicate outer fit")
            if set(node["fit_ids"]) & set(all_official) != set(all_official) - set(fold_ids[fold]):
                raise ValueError("outer fit has the wrong Official training IDs")
            outer_fits[key] = node
        elif scope == "outer_prediction":
            fold = int(node["metadata"].get("outer_fold", -1))
            key = (fold, str(node["voter"]))
            if fold not in range(5) or key in outer_predictions or node["target_fold"] != fold:
                raise ValueError("invalid or duplicate outer prediction")
            if set(node["pred_ids"]) != set(fold_ids[fold]):
                raise ValueError("outer prediction does not cover its authoritative fold")
            outer_predictions[key] = node
    if set(outer_fits) != set(outer_predictions):
        raise ValueError("outer fit and prediction rosters do not match")
    for key, prediction in outer_predictions.items():
        fit_node = outer_fits[key]
        if not fit_node["parent_digests"]:
            raise ValueError("outer fitted voter must link its fitted ancestors")
        if (prediction["parent_digests"] != [fit_node["artifact_sha256"]]
                or prediction["fit_ids"] != fit_node["fit_ids"]
                or prediction["fit_folds"] != fit_node["fit_folds"]):
            raise ValueError("outer prediction ancestry does not match its fitted model")
    if outer_fits:
        for voter in {key[1] for key in outer_fits}:
            if {(fold, voter) for fold in range(5)} - set(outer_fits):
                raise ValueError("each outer voter requires all five held-out folds")
    if len(slices) != 20:
        raise ValueError("directed slice ledger has incomplete coverage")
    records_seen: set[tuple[int, int]] = set()
    for record in slices:
        pair = (int(record.get("outer_fold", -1)), int(record.get("target_fold", -1)))
        if pair in records_seen or pair[0] not in range(5) or pair[1] not in range(5) or pair[0] == pair[1]:
            raise ValueError("duplicate or invalid directed-slice ledger record")
        records_seen.add(pair)
        if int(record.get("pair_code", -1)) != exclusion_pair_code(*pair):
            raise ValueError("directed-slice ledger has wrong pair code")
        expected = {voter for voter in voter_names}
        digests = record.get("prediction_digests", {})
        if set(digests) != expected or any(digests[voter] != directed[(pair[0], pair[1], voter)]["artifact_sha256"] for voter in expected):
            raise ValueError("directed-slice ledger prediction digests do not match")
    if len(records_seen) != 20:
        raise ValueError("directed-slice ledger must contain all 20 fold directions")
    for outer in range(5):
        observed = [row_id for target in range(5) if target != outer for row_id in directed[(outer, target, voter_names[0])]["pred_ids"]]
        expected = [row_id for fold, ids in fold_ids.items() if fold != outer for row_id in ids]
        if len(observed) != len(set(observed)) or set(observed) != set(expected):
            raise ValueError("four directed slices do not cover the exact outer-training IDs")
    return True


def _new_node(
    dag: ProvenanceDAG, *, voter: str, scope: str, excluded: Sequence[int], target: int | None,
    fit_ids: Sequence[str], fit_prompts: Sequence[str], pred_ids: Sequence[str], pred_prompts: Sequence[str],
    seed: int, parents: Sequence[str], payload: Any, metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return _add_provenance_node(dag, voter=voter, scope=scope, excluded=excluded,
                                target=target, fit_ids=fit_ids, fit_prompts=fit_prompts,
                                pred_ids=pred_ids, pred_prompts=pred_prompts, seed=seed,
                                parents=parents, payload=payload, metadata=metadata)


def _extract_voter_dag(dag: ProvenanceDAG, voter: str) -> dict[str, Any]:
    """Return one complete 10-pair/20-slice lineage view from a combined DAG."""
    graph = dag.to_dict()
    by_digest = {node["artifact_sha256"]: node for node in graph["nodes"]}
    selected = {node["artifact_sha256"] for node in graph["nodes"]
                if node["voter"] == voter and node["scope_kind"] in {
                    "directed_inner_slice", "outer_prediction",
                }}
    if len(selected) != 20:
        directed_count = sum(node["scope_kind"] == "directed_inner_slice" and node["voter"] == voter
                             for node in graph["nodes"])
        if directed_count != 20:
            raise ValueError(f"{voter} does not have twenty directed inner slices")
    pending = list(selected)
    while pending:
        node = by_digest[pending.pop()]
        for parent in node["parent_digests"]:
            if parent not in selected:
                selected.add(parent)
                pending.append(parent)
    nodes = [node for node in graph["nodes"] if node["artifact_sha256"] in selected]
    records = []
    for record in graph["directed_slices"]:
        digest = record["prediction_digests"].get(voter)
        if digest is None:
            continue
        records.append({
            "outer_fold": record["outer_fold"], "target_fold": record["target_fold"],
            "ids": list(record["ids"]), "prediction_digests": {voter: digest},
            "pair_code": record["pair_code"],
        })
    return {"schema_version": "ntl_r09_nested_provenance_v1", "nodes": nodes,
            "directed_slices": records}


def _build_fit_provenance_dag(
    *, voter: str, carrier_voter: str, excluded_folds: Sequence[int], seed: int, code: int,
    fit_ids: Sequence[Any], fit_prompts: Sequence[Any], carrier_fit_ids: Sequence[Any],
    carrier_fit_prompts: Sequence[Any], p1_ids: Sequence[Any], p2_ids: Sequence[Any],
    fit_artifacts: Mapping[str, str], nap_operator: WholeSoftNAP | None = None,
) -> ProvenanceDAG:
    """Build fitter-attached component lineage from the fitted component digests."""
    required = ("carrier_sha256", "gates_sha256", "mlp_sha256", "model_sha256")
    if any(not _is_sha256(fit_artifacts.get(key, "")) for key in required):
        raise ValueError("fitter must attach SHA-256 digests for all fitted components")
    producer = str(fit_artifacts.get("producer", "")).strip()
    if not producer:
        raise ValueError("fitter lineage must identify its producer")
    excluded = sorted(map(int, excluded_folds))
    full_fit = sorted(map(str, fit_ids))
    full_prompts = sorted(set(map(str, fit_prompts)))
    carrier_ids = sorted(map(str, carrier_fit_ids))
    carrier_prompts = sorted(set(map(str, carrier_fit_prompts)))
    p1 = sorted(map(str, p1_ids))
    p2 = sorted(map(str, p2_ids))
    expected_full = set(full_fit)
    if (len(excluded) not in (1, 2) or len(full_fit) != len(set(full_fit))
            or not set([*p1, *p2]) <= expected_full or set(p1) & set(p2)
            or set(carrier_ids) != expected_full - set(p2)):
        raise ValueError("fitter lineage IDs do not match its complete carrier/training partitions")
    metadata_base = {"expected_external_ids": sorted([*p1, *p2]), "fit_producer": producer}
    dag = ProvenanceDAG()
    carrier = _new_node(
        dag, voter=carrier_voter, scope="carrier_fit", excluded=excluded, target=None,
        fit_ids=carrier_ids, fit_prompts=carrier_prompts, pred_ids=[], pred_prompts=[], seed=seed,
        parents=[], payload={"component": "r08_mixer_carrier", "carrier_sha256": fit_artifacts["carrier_sha256"]},
        metadata={**metadata_base, "expected_external_ids": p1,
                  "fit_artifact_sha256": fit_artifacts["carrier_sha256"]},
    )
    operator_node = None
    if nap_operator is not None or fit_artifacts.get("nap_operator_sha256"):
        operator_hash = str(fit_artifacts.get("nap_operator_sha256", ""))
        if not _is_sha256(operator_hash):
            raise ValueError("NAP fitter must attach its operator artifact digest")
        operator_payload: Any = (
            {"U": nap_operator.U, "a": nap_operator.a, "mu": nap_operator.mu,
             "fit_carrier_sha256": nap_operator.fit_carrier_sha256}
            if nap_operator is not None else {"operator_sha256": operator_hash}
        )
        if nap_operator is not None and nested._hash_value(operator_payload) != operator_hash:
            raise ValueError("NAP fitter artifact digest does not match its fitted operator parameters")
        operator_node = _new_node(
            dag, voter=carrier_voter, scope="nap_operator_fit", excluded=excluded, target=None,
            fit_ids=carrier_ids, fit_prompts=carrier_prompts, pred_ids=[], pred_prompts=[], seed=seed,
            parents=[carrier["artifact_sha256"]], payload=operator_payload,
            metadata={**metadata_base, "expected_external_ids": p1,
                      "fit_artifact_sha256": operator_hash},
        )
    gates = _new_node(
        dag, voter=voter, scope="gates_fit", excluded=excluded, target=None,
        fit_ids=full_fit, fit_prompts=full_prompts, pred_ids=[], pred_prompts=[], seed=seed,
        parents=[carrier["artifact_sha256"]],
        payload={"component": "gates", "gates_sha256": fit_artifacts["gates_sha256"]},
        metadata={**metadata_base, "fit_artifact_sha256": fit_artifacts["gates_sha256"]},
    )
    mlp_parents = [carrier["artifact_sha256"], gates["artifact_sha256"]]
    if operator_node is not None:
        mlp_parents.append(operator_node["artifact_sha256"])
    mlp = _new_node(
        dag, voter=voter, scope="mlp_fit", excluded=excluded, target=None,
        fit_ids=full_fit, fit_prompts=full_prompts, pred_ids=[], pred_prompts=[], seed=seed,
        parents=mlp_parents,
        payload={"component": "mlp", "mlp_sha256": fit_artifacts["mlp_sha256"]},
        metadata={**metadata_base, "fit_artifact_sha256": fit_artifacts["mlp_sha256"]},
    )
    fit_parents = [carrier["artifact_sha256"], gates["artifact_sha256"], mlp["artifact_sha256"]]
    if operator_node is not None:
        fit_parents.append(operator_node["artifact_sha256"])
    is_inner = len(excluded) == 2
    fit_metadata: dict[str, Any] = {**metadata_base, "fit_artifact_sha256": fit_artifacts["model_sha256"]}
    if is_inner:
        fit_metadata["pair_code"] = int(code)
    else:
        fit_metadata["outer_fold"] = int(excluded[0])
    _new_node(
        dag, voter=voter, scope="inner_pair_fit" if is_inner else "outer_fit", excluded=excluded,
        target=None, fit_ids=full_fit, fit_prompts=full_prompts, pred_ids=[], pred_prompts=[], seed=seed,
        parents=fit_parents,
        payload={"component": "fitted_voter", "model_sha256": fit_artifacts["model_sha256"]},
        metadata=fit_metadata,
    )
    return dag


def _register_split_lineage(
    dag: ProvenanceDAG,
    direction_digests: dict[tuple[int, int, str], str], outer_prediction_digests: dict[tuple[int, int, str], str],
    *, seed: int, code: int, excluded_folds: Sequence[int], target_folds: Sequence[int],
    validation_indices: np.ndarray, fitted: Mapping[str, Mapping[str, Any]],
    fit_indices: np.ndarray, p1_indices: np.ndarray, p2_indices: np.ndarray,
    row_ids: np.ndarray, prompts: np.ndarray, fold_by_row: np.ndarray, is_inner: bool,
) -> None:
    roles = {arm: (arm == NO14B_ARM, arm in {"R09-D03", "R09-D04", NO14B_ARM}) for arm in fitted}
    existing_by_digest = {str(node["artifact_sha256"]): node for node in dag.nodes}
    existing_by_key = {str(node["artifact_key"]): str(node["artifact_sha256"]) for node in dag.nodes}
    full_fit = sorted(map(str, [*row_ids[fit_indices], *row_ids[p1_indices], *row_ids[p2_indices]]))
    full_prompts = sorted(set(map(str, [*prompts[fit_indices], *prompts[p1_indices], *prompts[p2_indices]])))
    p1_ids = sorted(map(str, row_ids[p1_indices]))
    p2_ids = sorted(map(str, row_ids[p2_indices]))
    fit_scope = "inner_pair_fit" if is_inner else "outer_fit"
    expected_excluded = sorted(map(int, excluded_folds))
    for arm, result in fitted.items():
        voter = f"{arm}_s{seed}"
        fit_artifacts = result.get("fit_artifacts")
        if not isinstance(fit_artifacts, Mapping):
            raise ValueError("fitter must attach lineage artifacts; scope-derived fallback lineage is forbidden")
        graph = result.get("fit_provenance_dag")
        if isinstance(graph, nested.ProvenanceDAG):
            graph = graph.to_dict()
        if not isinstance(graph, Mapping) or not isinstance(graph.get("nodes"), list):
            raise ValueError("fitter must attach its actual per-split ProvenanceDAG nodes")
        fit_nodes = [node for node in graph["nodes"]
                     if isinstance(node, Mapping) and node.get("voter") == voter
                     and node.get("scope_kind") == fit_scope]
        if len(fit_nodes) != 1:
            raise ValueError("fitter DAG must attach exactly one matching outer or pair fit node")
        fit_node = dict(fit_nodes[0])
        if (fit_node.get("excluded_folds") != expected_excluded
                or fit_node.get("target_fold") is not None
                or fit_node.get("fit_ids") != full_fit
                or fit_node.get("fit_prompts") != full_prompts
                or fit_node.get("fit_folds") != sorted(set(range(5)) - set(expected_excluded))
                or fit_node.get("metadata", {}).get("fit_artifact_sha256") != fit_artifacts.get("model_sha256")):
            raise ValueError("fitter attached a fit node with the wrong split, fit IDs, or model artifact")
        if is_inner and fit_node.get("metadata", {}).get("pair_code") != exclusion_pair_code(*expected_excluded):
            raise ValueError("fitter pair node does not match the symmetric exclusion code")
        if not is_inner and fit_node.get("metadata", {}).get("outer_fold") != expected_excluded[0]:
            raise ValueError("fitter outer node does not match the held-out fold")
        local_nodes = graph["nodes"]
        local_by_digest = {str(node["artifact_sha256"]): dict(node) for node in local_nodes}
        for node in local_nodes:
            for parent in node.get("parent_digests", []):
                if parent not in local_by_digest:
                    raise ValueError("fitter DAG is missing a fitted ancestor node")
        if any(str(node.get("scope_kind")) not in _ACTUAL_FIT_SCOPES for node in local_nodes):
            raise ValueError("fit DAG may contain only actual fitted component and voter nodes")
        carrier_nodes = [node for node in local_nodes if node.get("scope_kind") == "carrier_fit"]
        if len(carrier_nodes) != 1 or carrier_nodes[0].get("metadata", {}).get("fit_artifact_sha256") != fit_artifacts.get("carrier_sha256"):
            raise ValueError("fitter DAG must attach the actual carrier fit ancestor")
        if (sum(node.get("scope_kind") == "gates_fit" for node in local_nodes) != 1
                or sum(node.get("scope_kind") == "mlp_fit" for node in local_nodes) != 1):
            raise ValueError("fitter DAG must attach the actual gate and MLP fit ancestors")
        if roles[arm][1]:
            nap_nodes = [node for node in local_nodes if node.get("scope_kind") == "nap_operator_fit"]
            if len(nap_nodes) != 1 or nap_nodes[0].get("metadata", {}).get("fit_artifact_sha256") != fit_artifacts.get("nap_operator_sha256"):
                raise ValueError("NAP fitter DAG must attach the actual operator fit ancestor")
        for node in local_nodes:
            node = dict(node)
            digest = str(node.get("artifact_sha256", ""))
            key = str(node.get("artifact_key", ""))
            if digest in existing_by_digest:
                if existing_by_digest[digest] != node:
                    raise ValueError("fitter DAG reuses an artifact digest for different lineage nodes")
                continue
            if key in existing_by_key and existing_by_key[key] != digest:
                raise ValueError("fitter DAG artifact key collides with another fit lineage")
            dag.nodes.append(node)
            existing_by_digest[digest] = node
            existing_by_key[key] = digest
        full_fit_prompts = fit_node["fit_prompts"]
        logits_all = np.asarray(result["logits"], dtype=np.float64)
        for target_fold in target_folds:
            take = np.flatnonzero(fold_by_row[validation_indices] == int(target_fold))
            target_indices = validation_indices[take]
            z_target = np.ascontiguousarray(logits_all[take], dtype=np.float64)
            z_digest = nested.canonical_logits_sha256(z_target)
            scope = "directed_inner_slice" if is_inner else "outer_prediction"
            metadata = {
                "outer_fold": (next(value for value in expected_excluded if value != int(target_fold))
                               if is_inner else int(target_fold)),
                "logits_sha256": z_digest,
                "expected_external_ids": sorted([*p1_ids, *p2_ids]),
            }
            if is_inner:
                metadata.update({"pair_code": exclusion_pair_code(*expected_excluded),
                                 "fit_set_sha256": _array_sha256(np.asarray(full_fit, dtype="U")),
                                 "logits": z_target})
            pred_node = _new_node(
                dag, voter=voter, scope=scope, excluded=expected_excluded, target=int(target_fold),
                fit_ids=full_fit, fit_prompts=full_fit_prompts,
                pred_ids=list(map(str, row_ids[target_indices])),
                pred_prompts=list(map(str, prompts[target_indices])), seed=seed,
                parents=[str(fit_node["artifact_sha256"])],
                payload={"logits_fp64": z_target, "logits_sha256": z_digest}, metadata=metadata,
            )
            if is_inner:
                outer_fold = next(value for value in expected_excluded if value != int(target_fold))
                direction_digests[(int(outer_fold), int(target_fold), voter)] = pred_node["artifact_sha256"]
            else:
                outer_prediction_digests[(int(target_fold), int(seed), arm)] = pred_node["artifact_sha256"]


def _fit_default_arms(
    raw_by_backbone: Mapping[str, Any], labels: np.ndarray, prompt_keys: np.ndarray,
    source_groups: np.ndarray, row_pools: np.ndarray, row_ids: np.ndarray,
    official_fit: np.ndarray, p1_indices: np.ndarray, p2_indices: np.ndarray,
    validation_indices: np.ndarray, excluded_indices: np.ndarray, *,
    seed: int, code: int, arms: Sequence[str], excluded_folds: Sequence[int], epochs: int, device: str,
    contention_monitor: Any | None, stop_check: Callable[[], Any] | None, fold: int | None,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    by_roster: dict[tuple[str, ...], tuple[WholeSoftNAP | None, mixer.MixerCarrier | None, np.ndarray | None]] = {}
    rosters = {
        tuple(contracts.BACKBONE_ORDER[:3] if arm == NO14B_ARM else contracts.BACKBONE_ORDER)
        for arm in arms
    }
    for backbones in rosters:
        needs_nap = any(
            (arm == NO14B_ARM or _ARM_CONFIG[arm][1])
            and tuple(contracts.BACKBONE_ORDER[:3] if arm == NO14B_ARM else contracts.BACKBONE_ORDER) == backbones
            for arm in arms
        )
        nap = carrier = uniform = None
        if needs_nap:
            nap, carrier, uniform = _prepare_uniform_nap(
                raw_by_backbone, labels, prompt_keys, row_pools, row_ids,
                official_fit, p1_indices, p2_indices, excluded_indices,
                prep_seed=seed_schedule(seed, code)["preprocessing"], backbones=backbones,
                contention_monitor=contention_monitor, stop_check=stop_check,
            )
        by_roster[backbones] = (nap, carrier, uniform)
    for arm in arms:
        backbones = tuple(contracts.BACKBONE_ORDER[:3] if arm == NO14B_ARM else contracts.BACKBONE_ORDER)
        if arm == NO14B_ARM:
            gate_mode, use_nap = "learned", True
        else:
            gate_mode, use_nap = _ARM_CONFIG[arm]
        nap, _carrier, _uniform = by_roster[backbones]
        if arm == NO14B_ARM:
            # The R08 mixer accepts the diagnostic name through its same frozen
            # architecture and allocates [342,341,341] for this roster.
            result = _fit_r08_split(
                raw_by_backbone, labels, prompt_keys, source_groups, row_pools, row_ids,
                official_fit, p1_indices, p2_indices, validation_indices, excluded_indices,
                seed=seed, code=code, arm="R09-D04", backbones=backbones, nap=nap,
                excluded_folds=excluded_folds, voter_arm=NO14B_ARM,
                epochs=epochs, device=device, contention_monitor=contention_monitor,
                stop_check=stop_check, fold=fold,
            )
            result["arm"] = NO14B_ARM
            result["no14b_backbones"] = list(backbones)
        else:
            result = _fit_r08_split(
                raw_by_backbone, labels, prompt_keys, source_groups, row_pools, row_ids,
                official_fit, p1_indices, p2_indices, validation_indices, excluded_indices,
                seed=seed, code=code, arm=arm, backbones=backbones, nap=nap,
                excluded_folds=excluded_folds,
                epochs=epochs, device=device, contention_monitor=contention_monitor,
                stop_check=stop_check, fold=fold,
            )
        results[arm] = result
    standard_carriers = [
        bounded._carrier_fit_sha256(result["carrier"])
        for arm, result in results.items() if arm in ARMS and "carrier" in result
    ]
    if standard_carriers and len(set(standard_carriers)) != 1:
        raise AssertionError("D01–D04 did not reproduce the same fitted carrier")
    nap_results = [results[arm].get("whole_soft_nap") for arm in ("R09-D03", "R09-D04") if arm in results]
    nap_results = [value for value in nap_results if value is not None]
    if len(nap_results) > 1 and any(value is not nap_results[0] for value in nap_results[1:]):
        raise AssertionError("D03 and D04 must share the exact whole_soft_nap object")
    standard_arms = [arm for arm in ARMS if arm in results]
    if "R09-D03" in results and "R09-D04" in results:
        schedule = seed_schedule(seed, code)
        init_uniform = matched_initialization_digest(schedule["head"], gate_mode="uniform")
        init_learned = matched_initialization_digest(schedule["head"], gate_mode="learned")
        if init_uniform != init_learned:
            raise AssertionError("D03/D04 readout initialization is not matched")
        train_count = len(official_fit) + len(p1_indices) + len(p2_indices)
        mask_digest = bounded._mask_stream_sha256(
            train_count, contracts.BACKBONE_ORDER, epochs=epochs,
            head_seed=schedule["head"], mask_seed=schedule["atom_mask"],
        )
        for arm in ("R09-D03", "R09-D04"):
            results[arm]["matched_streams"] = {
                "seed_schedule": schedule, "readout_initialization_sha256": init_uniform,
                "atom_mask_sha256": mask_digest,
            }
        if results["R09-D03"]["matched_streams"] != results["R09-D04"]["matched_streams"]:
            raise AssertionError("D03/D04 initialization or atom-mask streams differ")
    for arm in standard_arms:
        if "matched_streams" not in results[arm]:
            results[arm]["matched_streams"] = {"seed_schedule": seed_schedule(seed, code)}
    return results


def _slice_raw_feature_map(raw_by_backbone: Mapping[str, Any], indices: np.ndarray) -> dict[str, Any]:
    sliced: dict[str, Any] = {}
    for name, value in raw_by_backbone.items():
        if isinstance(value, Mapping):
            sliced[name] = {key: np.asarray(block)[indices] for key, block in value.items()}
        else:
            sliced[name] = np.asarray(value)[indices]
    return sliced


def _callback_arms(
    fit_fn: Callable[..., Mapping[str, Any]], *, arms: Sequence[str], seed: int, code: int,
    fit_indices: np.ndarray, p1_indices: np.ndarray, p2_indices: np.ndarray,
    validation_indices: np.ndarray, excluded_indices: np.ndarray, labels: np.ndarray,
    row_ids: np.ndarray, prompt_keys: np.ndarray, source_groups: np.ndarray,
    row_pools: np.ndarray, raw_by_backbone: Mapping[str, Any], fold: int | None, pair: tuple[int, int] | None,
    contention_monitor: Any | None, stop_check: Callable[[], Any] | None,
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    fit_rows = np.concatenate((fit_indices, p1_indices, p2_indices)).astype(np.int64)
    carrier_rows = np.concatenate((fit_indices, p1_indices)).astype(np.int64)
    fit_raw = _slice_raw_feature_map(raw_by_backbone, fit_rows)
    carrier_raw = _slice_raw_feature_map(raw_by_backbone, carrier_rows)
    score_raw = _slice_raw_feature_map(raw_by_backbone, validation_indices)
    for arm in arms:
        _check_callbacks(contention_monitor, stop_check)
        returned = fit_fn(
            arm=arm, seed=seed, code=code, fit_row_ids=row_ids[fit_rows].copy(),
            fit_labels=labels[fit_rows].copy(), fit_prompt_keys=prompt_keys[fit_rows].copy(),
            fit_source_groups=source_groups[fit_rows].copy(), fit_row_pools=row_pools[fit_rows].copy(),
            fit_raw_by_backbone=fit_raw, carrier_raw_by_backbone=carrier_raw,
            score_raw_by_backbone=score_raw, score_count=int(len(validation_indices)),
            excluded_fold_count=int(len(excluded_indices)),
            outer_fold=fold, pair=pair,
            seed_schedule=seed_schedule(seed, code),
            training_config={"widths": [1024, 384, 384], "epochs": 45, "batch_size": 144,
                             "learning_rate": 0.0015, "weight_decay": 0.02,
                             "loss": {"ce": 0.65, "random_negative_supcon": 0.35},
                             "atom_dropout": 0.10, "gate_mode": _ARM_CONFIG.get(arm, ("learned", True))[0],
                             "backbone_widths": [342, 341, 341] if arm == NO14B_ARM else [256, 256, 256, 256]},
            contention_monitor=contention_monitor, stop_check=stop_check,
        )
        if not isinstance(returned, Mapping) or "logits" not in returned:
            raise ValueError("fit_fn must return a mapping containing logits")
        fit_artifacts = returned.get("fit_artifacts")
        if not isinstance(fit_artifacts, Mapping):
            raise ValueError("fit_fn must attach its actual component lineage artifacts")
        fit_provenance_dag = returned.get("fit_provenance_dag")
        if not isinstance(fit_provenance_dag, (ProvenanceDAG, Mapping)):
            raise ValueError("fit_fn must attach its actual per-split ProvenanceDAG")
        required_artifacts = ("carrier_sha256", "gates_sha256", "mlp_sha256", "model_sha256")
        if any(not _is_sha256(fit_artifacts.get(key, "")) for key in required_artifacts):
            raise ValueError("fit_fn component lineage artifacts must contain SHA-256 digests")
        if not str(fit_artifacts.get("producer", "")).strip():
            raise ValueError("fit_fn lineage artifacts must identify the actual fitter")
        if arm in {"R09-D03", "R09-D04", NO14B_ARM} and not _is_sha256(fit_artifacts.get("nap_operator_sha256", "")):
            raise ValueError("NAP fit_fn outputs must attach the fitted operator digest")
        logits = np.asarray(returned["logits"], dtype=np.float32)
        if logits.shape != (len(validation_indices), contracts.NUM_CLASSES) or not np.isfinite(logits).all():
            raise ValueError(f"fit_fn returned invalid logits for {arm}")
        results[arm] = {**dict(returned), "logits": logits, "fit_provenance_dag": fit_provenance_dag}
        _check_callbacks(contention_monitor, stop_check)
    return results


def _split_indices(
    roles: np.ndarray, folds: np.ndarray, row_ids: np.ndarray, *, excluded_folds: Sequence[int],
    target_folds: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    excluded_set = set(map(int, excluded_folds))
    target_set = set(map(int, target_folds))
    official = np.flatnonzero((roles == "official") & ~np.isin(folds, list(excluded_set)))
    p1 = np.flatnonzero(roles == "p1")
    p2 = np.flatnonzero(roles == "p2")
    excluded = np.flatnonzero((roles == "official") & np.isin(folds, list(excluded_set)))
    target = np.flatnonzero((roles == "official") & np.isin(folds, list(target_set)))
    return (_sorted_by_id(official, row_ids), _sorted_by_id(p1, row_ids),
            _sorted_by_id(p2, row_ids), _sorted_by_id(excluded, row_ids), _sorted_by_id(target, row_ids))


def run_track_d_convergence(
    raw_by_backbone: Mapping[str, Any], labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray, source_groups: Sequence[Any] | np.ndarray,
    row_pools: Sequence[Any] | np.ndarray, fold_by_row: Sequence[int] | np.ndarray,
    row_ids: Sequence[Any] | np.ndarray, *,
    b8_member_probabilities: Any | None = None, b8_row_ids: Sequence[Any] | None = None,
    epochs: int = 45, device: str = "cpu", fit_fn: Callable[..., Mapping[str, Any]] | None = None,
    strict_frozen_counts: bool = True, run_no14b: bool = True,
    contention_monitor: Any | None = None, stop_check: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Run matched D01–D04 fits, strict D04 calibration, fixed B8 overlays, and lineage.

    ``fit_fn`` is a lightweight injection point for deterministic synthetic
    acceptance tests. Production calls omit it and use the verified R08 fitter.
    """
    y = _labels_to_indices(labels)
    prompts = np.asarray(prompt_keys, dtype=object)
    sources = np.asarray(source_groups, dtype=object)
    roles = np.asarray([_role(value) for value in row_pools], dtype=object)
    folds = np.asarray(fold_by_row, dtype=np.int64)
    ids = np.asarray([str(value) for value in row_ids], dtype=object)
    n_rows = len(y)
    if any(value.ndim != 1 or len(value) != n_rows for value in (prompts, sources, roles, folds, ids)):
        raise ValueError("all Track D row metadata must align")
    if not set(roles.tolist()) <= {"official", "p1", "p2"}:
        raise ValueError("row_pools may contain only Official, P1, and P2 rows")
    if len(set(ids.tolist())) != len(ids):
        raise ValueError("row IDs must be unique")
    official = np.flatnonzero(roles == "official")
    if len(official) == 0 or set(folds[official].tolist()) != set(range(5)):
        raise ValueError("Official rows must cover all five frozen folds")
    if np.any((folds[official] < 0) | (folds[official] > 4)) or np.any(folds[roles != "official"] != -1):
        raise ValueError("only Official rows may have folds 0..4")
    counts = {fold: int(np.sum(folds[official] == fold)) for fold in range(5)}
    if strict_frozen_counts and counts != {fold: 180 for fold in range(5)}:
        raise ValueError("frozen R09 requires 180 Official rows in each of five folds")
    if int(epochs) != 45 and fit_fn is None:
        raise ValueError("production Track D training is frozen at 45 epochs")
    if b8_member_probabilities is not None:
        if b8_row_ids is None:
            raise ValueError("b8_row_ids are required to align the frozen overlay members")
        b8ids = [str(value) for value in b8_row_ids]
        if len(b8ids) != len(set(b8ids)) or set(b8ids) != set(ids[official]):
            raise ValueError("B8 overlay rows must exactly match official IDs")
        b8 = np.asarray(b8_member_probabilities, dtype=np.float64)
        if b8.shape == (8, len(b8ids), contracts.NUM_CLASSES):
            b8 = np.transpose(b8, (1, 0, 2))
        elif b8.shape != (len(b8ids), 8, contracts.NUM_CLASSES):
            raise ValueError("B8 fixed overlay members must have shape (8,N,18) or (N,8,18)")
        if not np.isfinite(b8).all():
            raise ValueError("B8 fixed overlay members must contain only finite probabilities")
        b8_index = {row_id: index for index, row_id in enumerate(b8ids)}
    else:
        b8_index, b8 = {}, None

    outer: dict[int, dict[int, dict[str, Any]]] = {seed: {} for seed in SEEDS}
    inner: dict[int, dict[int, dict[str, dict[str, Any]]]] = {seed: {k: {} for k in range(5)} for seed in SEEDS}
    temperature: dict[int, dict[int, float]] = {seed: {} for seed in SEEDS}
    dag = ProvenanceDAG()
    directed_digest_ledger: dict[tuple[int, int, str], str] = {}
    outer_prediction_digest_ledger: dict[tuple[int, int, str], str] = {}
    pair_fit_counts: dict[str, int] = {}
    # Outer folds: every seed uses the identical fold/code schedule across arms.
    for seed in SEEDS:
        for k in range(5):
            _check_callbacks(contention_monitor, stop_check)
            fit_ix, p1, p2, excluded_ix, val_ix = _split_indices(
                roles, folds, ids, excluded_folds=(k,), target_folds=(k,))
            code = k
            arms = (*ARMS, *((NO14B_ARM,) if run_no14b and seed == SEEDS[0] else ()))
            if fit_fn is None:
                fitted = _fit_default_arms(
                    raw_by_backbone, y, prompts, sources, roles, ids, fit_ix, p1, p2,
                    val_ix, excluded_ix, seed=seed, code=code, arms=arms, excluded_folds=(k,), epochs=int(epochs),
                    device=device, contention_monitor=contention_monitor, stop_check=stop_check, fold=k)
            else:
                fitted = _callback_arms(
                    fit_fn, arms=arms, seed=seed, code=code, fit_indices=fit_ix, p1_indices=p1,
                    p2_indices=p2, validation_indices=val_ix, excluded_indices=excluded_ix,
                    labels=y, row_ids=ids, prompt_keys=prompts, source_groups=sources,
                    row_pools=roles, raw_by_backbone=raw_by_backbone, fold=k, pair=None,
                    contention_monitor=contention_monitor, stop_check=stop_check)
            outer[seed][k] = fitted
            _register_split_lineage(
                dag, directed_digest_ledger, outer_prediction_digest_ledger,
                seed=seed, code=code, excluded_folds=(k,), target_folds=(k,),
                validation_indices=val_ix, fitted=fitted, fit_indices=fit_ix, p1_indices=p1,
                p2_indices=p2, row_ids=ids, prompts=prompts, fold_by_row=folds, is_inner=False,
            )

    # All ten unordered pair fits generate both directed slices from one fit.
    inner_arms_by_seed = {SEEDS[0]: ("R09-D03", "R09-D04"), SEEDS[1]: ("R09-D04",)}
    inner_logits_rows: dict[int, dict[int, dict[str, dict[str, np.ndarray]]]] = {
        seed: {k: {arm: {} for arm in inner_arms_by_seed[seed]} for k in range(5)} for seed in SEEDS
    }
    inner_label_rows: dict[int, dict[int, dict[str, dict[str, int]]]] = {
        seed: {k: {arm: {} for arm in inner_arms_by_seed[seed]} for k in range(5)} for seed in SEEDS
    }
    inner_slice_nodes: dict[int, dict[int, dict[str, list[dict[str, Any]]]]] = {
        seed: {k: {arm: [] for arm in inner_arms_by_seed[seed]} for k in range(5)} for seed in SEEDS
    }
    for seed in SEEDS:
        for lo in range(5):
            for hi in range(lo + 1, 5):
                _check_callbacks(contention_monitor, stop_check)
                pair_code = exclusion_pair_code(lo, hi)
                fit_ix, p1, p2, excluded_ix, val_ix = _split_indices(
                    roles, folds, ids, excluded_folds=(lo, hi), target_folds=(lo, hi))
                arms = inner_arms_by_seed[seed]
                if fit_fn is None:
                    fitted = _fit_default_arms(
                        raw_by_backbone, y, prompts, sources, roles, ids, fit_ix, p1, p2,
                        val_ix, excluded_ix, seed=seed, code=pair_code, arms=arms, excluded_folds=(lo, hi), epochs=int(epochs),
                        device=device, contention_monitor=contention_monitor, stop_check=stop_check, fold=None)
                else:
                    fitted = _callback_arms(
                        fit_fn, arms=arms, seed=seed, code=pair_code, fit_indices=fit_ix,
                        p1_indices=p1, p2_indices=p2, validation_indices=val_ix,
                        excluded_indices=excluded_ix, labels=y, row_ids=ids, prompt_keys=prompts,
                        source_groups=sources, row_pools=roles, raw_by_backbone=raw_by_backbone, fold=None,
                        pair=(lo, hi), contention_monitor=contention_monitor, stop_check=stop_check)
                _register_split_lineage(
                    dag, directed_digest_ledger, outer_prediction_digest_ledger,
                    seed=seed, code=pair_code, excluded_folds=(lo, hi), target_folds=(lo, hi),
                    validation_indices=val_ix, fitted=fitted, fit_indices=fit_ix, p1_indices=p1,
                    p2_indices=p2, row_ids=ids, prompts=prompts, fold_by_row=folds, is_inner=True,
                )
                for arm in arms:
                    result = fitted[arm]
                    voter_name = f"{arm}_s{seed}"
                    pair_fit_counts[voter_name] = pair_fit_counts.get(voter_name, 0) + 1
                    z_pair = np.asarray(result["logits"], dtype=np.float64)
                    for target in (lo, hi):
                        take = np.flatnonzero(folds[val_ix] == target)
                        target_ix = val_ix[take]
                        z = z_pair[take].astype(np.float32)
                        outer_fold = hi if target == lo else lo
                        for row_id, row_logits, label in zip(ids[target_ix], z, y[target_ix], strict=True):
                            inner_logits_rows[seed][outer_fold][arm][str(row_id)] = row_logits.copy()
                            inner_label_rows[seed][outer_fold][arm][str(row_id)] = int(label)
                        inner_slice_nodes[seed][outer_fold][arm].append({
                            "target_fold": target, "pair": (lo, hi), "ids": ids[target_ix].astype(str).tolist(),
                            "logits": z.copy(), "labels": y[target_ix].copy(),
                            "pair_fit_sha256": _array_sha256(z_pair),
                        })
    for seed in SEEDS:
        for k in range(5):
            expected_ix = _sorted_by_id(np.flatnonzero((roles == "official") & (folds != k)), ids)
            expected_ids = ids[expected_ix].astype(str).tolist()
            for arm in inner_arms_by_seed[seed]:
                values = inner_logits_rows[seed][k][arm]
                if set(values) != set(expected_ids) or len(values) != len(expected_ids):
                    raise ValueError(f"{arm} inner OOF must cover each outer-training row exactly once")
                order = expected_ids
                z = np.stack([values[row_id] for row_id in order]).astype(np.float64)
                y_inner = np.asarray([inner_label_rows[seed][k][arm][row_id] for row_id in order], dtype=np.int64)
                if strict_frozen_counts and len(order) != 720:
                    raise ValueError("each outer fold requires exactly 720 inner OOF rows")
                inner[seed][k][arm] = {
                    "ids": order, "logits": z, "labels": y_inner,
                    "metrics": _prompt_metrics(z, y_inner),
                    "directed_slices": inner_slice_nodes[seed][k][arm],
                }
        # D04 temperatures are estimated independently per seed and outer fold.
        for k in range(5):
            bundle = inner[seed][k]["R09-D04"]
            _check_callbacks(contention_monitor, stop_check)
            temperature[seed][k] = nested.fit_inverse_temperature(
                bundle["logits"], bundle["labels"], u_min=0.2, u_max=4.0, steps=80)
            _check_callbacks(contention_monitor, stop_check)

    panel_dag_voters = (f"R09-D03_s{SEEDS[0]}", f"R09-D04_s{SEEDS[0]}", f"R09-D04_s{SEEDS[1]}")
    for outer_fold in range(5):
        for target_fold in range(5):
            if outer_fold == target_fold:
                continue
            digests = {voter: directed_digest_ledger[(outer_fold, target_fold, voter)]
                       for voter in panel_dag_voters}
            dag.add_directed_slice(
                outer_fold=outer_fold, target_fold=target_fold,
                ids=ids[np.flatnonzero((roles == "official") & (folds == target_fold))].astype(str).tolist(),
                prediction_digests=digests,
                pair_code=exclusion_pair_code(outer_fold, target_fold),
            )
    calibration_digests: dict[tuple[int, int], str] = {}
    for seed in SEEDS:
        d04_voter = f"R09-D04_s{seed}"
        for k in range(5):
            bundle = inner[seed][k]["R09-D04"]
            inner_ids = list(bundle["ids"])
            id_to_row = {str(row_id): index for index, row_id in enumerate(ids)}
            parent_digests = [directed_digest_ledger[(k, target, d04_voter)]
                              for target in range(5) if target != k]
            calibration_node = _new_node(
                dag, voter=f"{d04_voter}_temperature", scope="calibration_fit", excluded=(k,),
                target=None, fit_ids=inner_ids,
                fit_prompts=[str(prompts[id_to_row[row_id]]) for row_id in inner_ids],
                pred_ids=[], pred_prompts=[], seed=seed, parents=parent_digests,
                payload={"inverse_temperature": temperature[seed][k],
                         "logits_fp64": bundle["logits"], "labels": bundle["labels"]},
                metadata={"outer_fold": k, "inner_rows": len(inner_ids), "expected_external_ids": []},
            )
            calibration_digests[(seed, k)] = calibration_node["artifact_sha256"]

    overlays: dict[str, dict[int, np.ndarray]] = {}
    overlay_by_seed: dict[int, dict[str, dict[int, np.ndarray]]] = {seed: {} for seed in SEEDS}
    if b8 is not None:
        for seed in SEEDS:
            raw_by_fold: dict[int, np.ndarray] = {}
            temp_by_fold: dict[int, np.ndarray] = {}
            for k in range(5):
                out_ix = _sorted_by_id(np.flatnonzero((roles == "official") & (folds == k)), ids)
                out_ids = ids[out_ix].astype(str)
                member = np.stack([b8[b8_index[row_id]] for row_id in out_ids])
                z = np.asarray(outer[seed][k]["R09-D04"]["logits"], dtype=np.float64)
                raw_by_fold[k] = pool_fixed_b8_overlay(member, z, inverse_temperature=1.0)
                temp_by_fold[k] = pool_fixed_b8_overlay(member, z, inverse_temperature=temperature[seed][k])
                out_prompts = list(map(str, prompts[out_ix]))
                fit_ix, p1, p2, _excluded_ix, _val_ix = _split_indices(
                    roles, folds, ids, excluded_folds=(k,), target_folds=(k,))
                full_fit_ids = sorted([*map(str, ids[fit_ix]), *map(str, ids[p1]), *map(str, ids[p2])])
                full_fit_prompts = sorted(set([*map(str, prompts[fit_ix]), *map(str, prompts[p1]), *map(str, prompts[p2])]))
                b8_digest = _array_sha256(b8)
                for rule, probability, calibrated in (
                    ("R09-D04__B8_overlay", raw_by_fold[k], False),
                    ("R09-D04_temp__B8_overlay", temp_by_fold[k], True),
                ):
                    parents = [outer_prediction_digest_ledger[(k, seed, "R09-D04")]]
                    if calibrated:
                        parents.append(calibration_digests[(seed, k)])
                    _new_node(
                        dag, voter=f"{rule}_s{seed}", scope="pooled_outer_prediction", excluded=(k,),
                        target=k, fit_ids=full_fit_ids, fit_prompts=full_fit_prompts,
                        pred_ids=out_ids.tolist(), pred_prompts=out_prompts, seed=seed,
                        parents=parents, payload={"probabilities": probability, "fixed_b8_sha256": b8_digest},
                        metadata={"outer_fold": k, "fixed_b8_sha256": b8_digest,
                                  "expected_external_ids": sorted([*map(str, ids[p1]), *map(str, ids[p2])])},
                    )
            overlay_by_seed[seed]["R09-D04__B8_overlay"] = raw_by_fold
            overlay_by_seed[seed]["R09-D04_temp__B8_overlay"] = temp_by_fold
        overlays = overlay_by_seed[SEEDS[0]]

    fold_metrics: dict[int, dict[int, dict[str, dict[str, float]]]] = {}
    factorial: dict[int, dict[int, dict[str, float]]] = {}
    no14b_diagnostic: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        fold_metrics[seed] = {}
        factorial[seed] = {}
        for k in range(5):
            ix = _sorted_by_id(np.flatnonzero((roles == "official") & (folds == k)), ids)
            fold_metrics[seed][k] = {
                arm: _prompt_metrics(outer[seed][k][arm]["logits"], y[ix]) for arm in ARMS
            }
            factorial[seed][k] = factorial_contrasts(fold_metrics[seed][k])
            if seed == SEEDS[0] and NO14B_ARM in outer[seed][k]:
                no14b_score = _prompt_metrics(outer[seed][k][NO14B_ARM]["logits"], y[ix])
                d04_score = fold_metrics[seed][k]["R09-D04"]
                no14b_diagnostic[k] = {
                    "metrics": no14b_score,
                    "delta_hits_vs_D04": no14b_score["hits"] - d04_score["hits"],
                    "delta_log_loss_vs_D04": no14b_score["log_loss"] - d04_score["log_loss"],
                    "elapsed_sec": outer[seed][k][NO14B_ARM].get("fold_report", {}).get("elapsed_sec"),
                    "backbones": outer[seed][k][NO14B_ARM].get("no14b_backbones", list(contracts.BACKBONE_ORDER[:3])),
                }
    fold_ids = {k: ids[np.flatnonzero((roles == "official") & (folds == k))].astype(str).tolist()
                for k in range(5)}
    external_ids = ids[np.flatnonzero((roles == "p1") | (roles == "p2"))].astype(str).tolist()
    verify_r09_provenance_dag(dag, fold_ids, voters=panel_dag_voters, external_fit_ids=external_ids)
    if any(pair_fit_counts.get(voter) != 10 for voter in panel_dag_voters):
        raise AssertionError("D03/D04 each require ten symmetric pair fits per registered seed")
    provenance_by_voter = {voter: _extract_voter_dag(dag, voter) for voter in panel_dag_voters}
    official_order = _sorted_by_id(official, ids)
    canonical_ids = ids[official_order].astype(str)
    canonical_labels = y[official_order]
    canonical_folds = folds[official_order]
    row_position = {row_id: position for position, row_id in enumerate(canonical_ids)}
    oof_frames_by_seed: dict[int, dict[str, pd.DataFrame]] = {}
    for seed in SEEDS:
        seed_frames: dict[str, pd.DataFrame] = {}
        arm_names = list(ARMS)
        if all(NO14B_ARM in outer[seed][fold] for fold in range(5)):
            arm_names.append(NO14B_ARM)
        for arm in arm_names:
            combined_logits = np.empty((len(canonical_ids), contracts.NUM_CLASSES), dtype=np.float64)
            for fold in range(5):
                fold_indices = _sorted_by_id(np.flatnonzero((roles == "official") & (folds == fold)), ids)
                positions = np.asarray([row_position[str(ids[index])] for index in fold_indices], dtype=np.int64)
                block = np.asarray(outer[seed][fold][arm]["logits"], dtype=np.float64)
                if block.shape != (len(positions), contracts.NUM_CLASSES):
                    raise ValueError(f"{arm} fold-{fold} logits do not align with Official IDs")
                combined_logits[positions] = block
            seed_frames[arm] = _oof_dataframe(
                canonical_ids, combined_logits, canonical_labels, canonical_folds,
            )
        for overlay_name, fold_probabilities in overlay_by_seed[seed].items():
            combined_probabilities = np.empty((len(canonical_ids), contracts.NUM_CLASSES), dtype=np.float64)
            for fold in range(5):
                fold_indices = _sorted_by_id(np.flatnonzero((roles == "official") & (folds == fold)), ids)
                positions = np.asarray([row_position[str(ids[index])] for index in fold_indices], dtype=np.int64)
                block = np.asarray(fold_probabilities[fold], dtype=np.float64)
                if block.shape != (len(positions), contracts.NUM_CLASSES):
                    raise ValueError(f"{overlay_name} fold-{fold} probabilities do not align with Official IDs")
                combined_probabilities[positions] = block
            equivalent_logits = np.log(combined_probabilities)
            seed_frames[overlay_name] = _oof_dataframe(
                canonical_ids, equivalent_logits, canonical_labels, canonical_folds,
                probabilities=combined_probabilities,
            )
        oof_frames_by_seed[seed] = seed_frames
    return {
        "outer": outer, "inner": inner, "inverse_temperature": temperature,
        "overlay_readouts": overlays, "overlay_readouts_by_seed": overlay_by_seed,
        "oof_dataframes": oof_frames_by_seed[SEEDS[0]],
        "oof_dataframes_by_seed": oof_frames_by_seed,
        "fold_metrics": fold_metrics, "factorial_contrasts": factorial,
        "no14b_diagnostic": no14b_diagnostic,
        "pair_fit_counts": pair_fit_counts, "official_fold_counts": counts,
        "provenance_dag": dag, "provenance_dag_by_voter": provenance_by_voter,
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }


def score_no14b_inference(
    model: mixer.MixerReadoutModel, atoms_by_backbone: Mapping[str, Any],
    operator: WholeSoftNAP, *, device: str = "cpu",
) -> np.ndarray:
    """Score D04 while replacing the final backbone block with fit-only μ."""
    names = tuple(model.mixer.backbones)
    if len(names) != 4 or set(names) != set(atoms_by_backbone):
        raise ValueError("fixed-fit No-14B control requires the four-backbone D04 model")
    values = {name: torch.as_tensor(atoms_by_backbone[name], dtype=torch.float32, device=device) for name in names}
    if len({tensor.shape[0] for tensor in values.values()}) != 1:
        raise ValueError("No-14B atoms must share a row count")
    class _ReplaceLastAndNAP(nn.Module):
        def __init__(self, fitted_operator: WholeSoftNAP, last_width: int) -> None:
            super().__init__()
            self.nap = _TorchWholeSoftNAP(fitted_operator)
            self.last_width = int(last_width)
            self.register_buffer("last_mu", torch.as_tensor(fitted_operator.mu[-last_width:], dtype=torch.float32))

        def forward(self, carrier: torch.Tensor) -> torch.Tensor:
            replaced = torch.cat((carrier[:, :-self.last_width], self.last_mu.expand(len(carrier), -1)), dim=1)
            return self.nap(replaced)

    last_width = model.mixer.widths[-1]
    op = _ReplaceLastAndNAP(operator, last_width).to(device)
    model = model.to(device)
    model.eval()
    with torch.inference_mode():
        logits, _embedding = model(values, operator_fn=op)
    return logits.detach().cpu().numpy().astype(np.float32)


def _bundle_metrics(bundle: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    required = {"ids", "logits", "labels"}
    if required - set(bundle):
        raise ValueError("inner/outer voter bundle needs ids, logits, and labels")
    ids = [str(value) for value in bundle["ids"]]
    if len(ids) != len(set(ids)):
        raise ValueError("voter bundle IDs contain duplicates")
    z = np.asarray(bundle["logits"], dtype=np.float64)
    y = _labels_to_indices(bundle["labels"])
    if z.shape != (len(ids), contracts.NUM_CLASSES) or len(y) != len(ids) or not np.isfinite(z).all():
        raise ValueError("voter logits, labels, and IDs are misaligned")
    return z, y, ids


def _candidate_rank(candidate: Mapping[str, Any], outer_fold: int, expected_ids: Sequence[str]) -> tuple[int, float, str]:
    inner = candidate["inner"][outer_fold]
    z, y, ids = _bundle_metrics(inner)
    if set(ids) != set(expected_ids) or len(ids) != len(expected_ids):
        raise ValueError("candidate inner IDs must exactly cover outer-training Official rows")
    order = {row_id: i for i, row_id in enumerate(ids)}
    ordered_z = np.stack([z[order[row_id]] for row_id in expected_ids])
    ordered_y = np.asarray([y[order[row_id]] for row_id in expected_ids], dtype=np.int64)
    metric = _prompt_metrics(ordered_z, ordered_y)
    return (-int(metric["hits"]), float(metric["log_loss"]), str(candidate["registry_id"]))


def _panel_registry_id(value: Any) -> str:
    registry_id = str(value)
    return registry_id[4:] if registry_id.startswith("R09-") else registry_id


def _candidate_voter(candidate: Mapping[str, Any]) -> str:
    return str(candidate.get("provenance_voter", candidate["registry_id"]))


def _validate_inner_provenance(
    candidate: Mapping[str, Any], outer_ids: Mapping[int, Sequence[str]], *, external_fit_ids: Sequence[Any],
) -> dict[str, Any]:
    graph = candidate.get("provenance_dag")
    if graph is None:
        raise ValueError("each panel candidate must carry a complete provenance DAG")
    verify_r09_provenance_dag(graph, outer_ids, voters=(_candidate_voter(candidate),),
                              external_fit_ids=external_fit_ids)
    return graph.to_dict() if isinstance(graph, nested.ProvenanceDAG) else dict(graph)


def _validate_candidate_prediction_digests(
    candidate: Mapping[str, Any], graph: Mapping[str, Any], outer_fold: int,
) -> None:
    voter = _candidate_voter(candidate)
    nodes = [node for node in graph["nodes"] if node["voter"] == voter]
    inner_z, _inner_y, inner_ids = _bundle_metrics(candidate["inner"][outer_fold])
    inner_positions = {row_id: index for index, row_id in enumerate(inner_ids)}
    slices = [node for node in nodes if node["scope_kind"] == "directed_inner_slice"
              and int(node["metadata"].get("outer_fold", -1)) == int(outer_fold)]
    if len(slices) != 4:
        raise ValueError("candidate provenance must include four directed inner slices per outer fold")
    for node in slices:
        pred_ids = [str(value) for value in node["pred_ids"]]
        try:
            z = np.stack([inner_z[inner_positions[row_id]] for row_id in pred_ids])
        except KeyError as exc:
            raise ValueError("candidate inner logits do not cover provenance prediction IDs") from exc
        if nested.canonical_logits_sha256(z) != node["metadata"].get("logits_sha256"):
            raise ValueError("candidate inner logits do not match canonical provenance digests")
    outer_z, _outer_y, outer_ids = _bundle_metrics(candidate["outer"][outer_fold])
    outer_positions = {row_id: index for index, row_id in enumerate(outer_ids)}
    outer_node = next((node for node in nodes if node["scope_kind"] == "outer_prediction"
                       and int(node["target_fold"]) == int(outer_fold)), None)
    if outer_node is None:
        raise ValueError("candidate provenance must include each outer prediction")
    pred_ids = [str(value) for value in outer_node["pred_ids"]]
    z = np.stack([outer_z[outer_positions[row_id]] for row_id in pred_ids])
    if nested.canonical_logits_sha256(z) != outer_node["metadata"].get("logits_sha256"):
        raise ValueError("candidate outer logits do not match canonical provenance digests")


def _merge_candidate_provenance(
    candidates: Sequence[Mapping[str, Any]],
) -> tuple[ProvenanceDAG, tuple[str, ...]]:
    merged = ProvenanceDAG()
    by_digest: dict[str, dict[str, Any]] = {}
    by_key: dict[str, str] = {}
    records: dict[tuple[int, int], dict[str, Any]] = {}
    voters: set[str] = set()
    for candidate in candidates:
        voter = _candidate_voter(candidate)
        voters.add(voter)
        graph = candidate["_validated_graph"]
        for node in graph["nodes"]:
            digest = str(node["artifact_sha256"])
            key = str(node["artifact_key"])
            if key in by_key and by_key[key] != digest:
                raise ValueError("candidate DAGs collide on a provenance artifact key")
            by_key[key] = digest
            by_digest.setdefault(digest, dict(node))
        for record in graph["directed_slices"]:
            pair = (int(record["outer_fold"]), int(record["target_fold"]))
            current = records.setdefault(pair, {
                "outer_fold": pair[0], "target_fold": pair[1], "ids": list(record["ids"]),
                "prediction_digests": {}, "pair_code": int(record["pair_code"]),
            })
            if current["ids"] != list(record["ids"]) or current["pair_code"] != int(record["pair_code"]):
                raise ValueError("candidate directed-slice ledgers disagree on IDs or pair code")
            digest = record["prediction_digests"].get(voter)
            if digest is None or voter in current["prediction_digests"]:
                raise ValueError("candidate directed-slice ledger has a missing or duplicate voter")
            current["prediction_digests"][voter] = digest
    merged.nodes = list(by_digest.values())
    merged.directed_slices = [records[pair] for pair in sorted(records)]
    return merged, tuple(sorted(voters))


def _pool_voter_logits(logits: Sequence[np.ndarray], temperatures: Sequence[float]) -> np.ndarray:
    if not logits or len(logits) != len(temperatures):
        raise ValueError("voter logits and temperatures must be a nonempty aligned roster")
    rows = len(logits[0])
    if any(np.asarray(z).shape != (rows, contracts.NUM_CLASSES) for z in logits):
        raise ValueError("panel voters must have aligned (N,18) logits")
    log_components = [
        _log_softmax(np.asarray(z, dtype=np.float64) * float(u)) for z, u in zip(logits, temperatures, strict=True)
    ]
    return softmax(np.mean(np.stack(log_components, axis=0), axis=0, dtype=np.float64))


def run_g_r09_panel(
    candidate_bundles: Sequence[Mapping[str, Any]],
    outer_fold_ids_by_fold: Mapping[int, Sequence[Any]], *,
    outer_labels_by_fold: Mapping[int, Sequence[Any]],
    official_labels_by_id: Mapping[str, Any],
    external_fit_ids: Sequence[Any] = (),
    expected_inner_rows: int | None = 720,
    contention_monitor: Any | None = None, stop_check: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Select A/C/D (+ optional lawful fourth lane) only from strict inner OOF.

    Each bundle has ``registry_id``, ``track`` (A/C/D/B), ``inner`` keyed by
    outer fold, ``outer`` keyed by outer fold, and a complete ``provenance_dag``.
    """
    if set(map(int, outer_fold_ids_by_fold)) != set(range(5)) or set(map(int, outer_labels_by_fold)) != set(range(5)):
        raise ValueError("G_r09 requires all five outer ID and label folds")
    original_outer_ids = {int(k): [str(value) for value in values] for k, values in outer_fold_ids_by_fold.items()}
    outer_labels_canonical: dict[int, list[Any]] = {}
    official_ids: dict[int, list[str]] = {}
    for fold in range(5):
        raw_ids = original_outer_ids[fold]
        raw_labels = list(outer_labels_by_fold[fold])
        if len(raw_ids) != len(raw_labels) or len(raw_ids) != len(set(raw_ids)):
            raise ValueError("outer IDs and labels must be aligned and unique")
        labels_by_id = dict(zip(raw_ids, raw_labels, strict=True))
        official_ids[fold] = sorted(raw_ids)
        outer_labels_canonical[fold] = [labels_by_id[row_id] for row_id in official_ids[fold]]
    if len([row_id for values in official_ids.values() for row_id in values]) != len(
        {row_id for values in official_ids.values() for row_id in values}
    ):
        raise ValueError("authoritative outer-fold ID sets overlap")
    if expected_inner_rows == 720 and any(len(official_ids[fold]) != 180 for fold in range(5)):
        raise ValueError("frozen G_r09 requires exactly 180 Official IDs in each outer fold")
    authoritative_ids = {row_id for values in official_ids.values() for row_id in values}
    truth_mapping = {str(key): value for key, value in official_labels_by_id.items()}
    if set(truth_mapping) != authoritative_ids:
        raise ValueError("official_labels_by_id must exactly cover the authoritative 900 Dev IDs")
    ordered_truth = _labels_to_indices([truth_mapping[row_id] for fold in range(5) for row_id in official_ids[fold]])
    truth_by_id = dict(zip([row_id for fold in range(5) for row_id in official_ids[fold]],
                           ordered_truth.tolist(), strict=True))
    for fold in range(5):
        supplied_outer_truth = _labels_to_indices(outer_labels_canonical[fold])
        expected_outer_truth = np.asarray([truth_by_id[row_id] for row_id in official_ids[fold]], dtype=np.int64)
        if not np.array_equal(supplied_outer_truth, expected_outer_truth):
            raise ValueError("outer_labels_by_fold disagrees with official_labels_by_id")
    candidate_by_id: dict[str, Mapping[str, Any]] = {}
    by_track: dict[str, list[Mapping[str, Any]]] = {"A": [], "C": [], "D": [], "B": []}
    for candidate in candidate_bundles:
        registry_id = str(candidate.get("registry_id", ""))
        track = str(candidate.get("track", "")).upper()
        if not registry_id or registry_id in candidate_by_id or track not in by_track:
            raise ValueError("candidate registry IDs must be unique and have track A/C/D/B")
        if _panel_registry_id(registry_id) in _FORBIDDEN_PANEL_IDS:
            raise ValueError("A06 and C05 stay outside G_r09 selection")
        if candidate.get("global_oof") is not None or candidate.get("source_scope") in {"global_oof", "outer_oof"}:
            raise ValueError("global OOF bundles are not eligible for panel selection")
        validated_graph = _validate_inner_provenance(candidate, official_ids, external_fit_ids=external_fit_ids)
        normalized_candidate = {**candidate, "_validated_graph": validated_graph}
        if set(map(int, candidate.get("inner", {}))) != set(range(5)) or set(map(int, candidate.get("outer", {}))) != set(range(5)):
            raise ValueError("candidate must include all five strict inner and outer fold bundles")
        for k in range(5):
            inner_z, inner_y, inner_ids = _bundle_metrics(normalized_candidate["inner"][k])
            expected = [row_id for fold, ids in official_ids.items() if fold != k for row_id in ids]
            if len(inner_ids) != len(expected) or set(inner_ids) != set(expected):
                raise ValueError("inner candidate table is not the exact outer-training ID set")
            authoritative_inner_y = np.asarray([truth_by_id[row_id] for row_id in inner_ids], dtype=np.int64)
            if not np.array_equal(inner_y, authoritative_inner_y):
                raise ValueError("candidate inner labels disagree with authoritative Official labels")
            if expected_inner_rows is not None and len(expected) != int(expected_inner_rows):
                raise ValueError("inner candidate table has the wrong frozen row count")
            outer_z, outer_y, outer_ids = _bundle_metrics(normalized_candidate["outer"][k])
            if set(outer_ids) != set(official_ids[k]) or len(outer_ids) != len(official_ids[k]):
                raise ValueError("outer candidate table must score exactly its held-out fold")
            authoritative_outer_y = np.asarray([truth_by_id[row_id] for row_id in outer_ids], dtype=np.int64)
            if not np.array_equal(outer_y, authoritative_outer_y):
                raise ValueError("candidate outer labels disagree with authoritative Official labels")
            _validate_candidate_prediction_digests(normalized_candidate, validated_graph, k)
        candidate_by_id[registry_id] = normalized_candidate
        by_track[track].append(normalized_candidate)
    if not by_track["A"] or not by_track["C"] or not by_track["D"]:
        raise ValueError("G_r09 requires at least one complete candidate in tracks A, C, and D")

    selections: dict[int, list[Mapping[str, Any]]] = {}
    control_registry = dict(candidate_by_id)
    control_registry.update({_panel_registry_id(key): value for key, value in candidate_by_id.items()})
    selected_fourth: dict[int, Mapping[str, Any] | None] = {}
    for k in range(5):
        expected_inner = [row_id for fold, ids in official_ids.items() if fold != k for row_id in ids]
        chosen: list[Mapping[str, Any]] = []
        for track in G_TRACKS:
            eligible = [candidate for candidate in by_track[track]
                        if bool(candidate.get("eligible", True))
                        and _panel_registry_id(candidate["registry_id"]) in _PANEL_REGISTRIES[track]]
            if track == "A":
                eligible = [candidate for candidate in eligible if _a_candidate_passes_control(
                    {**candidate, "candidate_registry": control_registry}, k, expected_inner)]
            if track == "C":
                eligible = [candidate for candidate in eligible if _c_candidate_supported(candidate, k)]
            if not eligible:
                if track == "A":
                    raise ValueError("No admissible A candidate: G_r09 is unavailable")
                raise ValueError(f"No eligible {track} candidate for outer fold {k}")
            chosen.append(sorted(eligible, key=lambda candidate: _candidate_rank(candidate, k, expected_inner))[0])
        fourth = _choose_fourth(by_track["B"], k, expected_inner)
        selections[k] = chosen
        selected_fourth[k] = fourth
    four_voter = all(candidate is not None for candidate in selected_fourth.values())
    if four_voter:
        for k in range(5):
            selections[k].append(selected_fourth[k])  # type: ignore[arg-type]
    panel_name = "G_r09" if four_voter else "G_r09_3voter"
    raw_predictor_name = f"{panel_name}_raw"
    temp_predictor_name = f"{panel_name}_temp"

    panel_dag, panel_dag_voters = _merge_candidate_provenance(list(candidate_by_id.values()))
    verify_r09_provenance_dag(panel_dag, official_ids, voters=panel_dag_voters,
                              external_fit_ids=external_fit_ids)
    inner_node_lookup = {
        (int(node["metadata"]["outer_fold"]), int(node["target_fold"]), str(node["voter"])): node
        for node in panel_dag.nodes if node["scope_kind"] == "directed_inner_slice"
    }
    outer_prediction_lookup = {
        (int(node["target_fold"]), str(node["voter"])): node
        for node in panel_dag.nodes if node["scope_kind"] == "outer_prediction"
    }
    selection_nodes: dict[int, dict[str, Any]] = {}
    selection_parent_digests: dict[int, list[str]] = {}
    for k in range(5):
        expected_inner = [row_id for fold, values in official_ids.items() if fold != k for row_id in values]
        parents = [inner_node_lookup[(k, target, voter)]["artifact_sha256"]
                   for voter in panel_dag_voters for target in range(5) if target != k]
        prompts = sorted({prompt for voter in panel_dag_voters for target in range(5) if target != k
                          for prompt in inner_node_lookup[(k, target, voter)]["pred_prompts"]})
        ranks = {
            candidate_id: _candidate_rank(candidate, k, expected_inner)
            for candidate_id, candidate in candidate_by_id.items()
        }
        selected_ids = [str(candidate["registry_id"]) for candidate in selections[k]]
        selection_node = _new_node(
            panel_dag, voter=f"{panel_name}_selection", scope="panel_selection_fit", excluded=(k,),
            target=None, fit_ids=expected_inner, fit_prompts=prompts, pred_ids=[], pred_prompts=[],
            seed=SEEDS[0], parents=parents, payload={"selected_registry_ids": selected_ids, "inner_ranks": ranks},
            metadata={"outer_fold": k, "inner_rows": len(expected_inner),
                      "selected_registry_ids": selected_ids, "expected_external_ids": []},
        )
        selection_nodes[k] = selection_node
        selection_parent_digests[k] = parents

    per_fold: dict[int, dict[str, Any]] = {}
    panel_calibration_nodes: dict[tuple[int, str], dict[str, Any]] = {}
    for k in range(5):
        roster = selections[k]
        expected_inner = [row_id for fold, ids in official_ids.items() if fold != k for row_id in ids]
        temperatures: list[float] = []
        inner_tables: list[tuple[np.ndarray, np.ndarray, list[str]]] = []
        outer_tables: list[tuple[np.ndarray, np.ndarray, list[str]]] = []
        for candidate in roster:
            _check_callbacks(contention_monitor, stop_check)
            z_i, y_i, ids_i = _bundle_metrics(candidate["inner"][k])
            index_i = {row_id: i for i, row_id in enumerate(ids_i)}
            z_i = np.stack([z_i[index_i[row_id]] for row_id in expected_inner])
            y_i = np.asarray([y_i[index_i[row_id]] for row_id in expected_inner])
            u = nested.fit_inverse_temperature(z_i, y_i, u_min=0.2, u_max=4.0, steps=80)
            _check_callbacks(contention_monitor, stop_check)
            temperatures.append(float(u))
            inner_tables.append((z_i, y_i, expected_inner))
            voter = _candidate_voter(candidate)
            candidate_id = str(candidate["registry_id"])
            inner_parents = [inner_node_lookup[(k, target, voter)]["artifact_sha256"]
                             for target in range(5) if target != k]
            inner_prompts = sorted({prompt for target in range(5) if target != k
                                    for prompt in inner_node_lookup[(k, target, voter)]["pred_prompts"]})
            calibration_node = _new_node(
                panel_dag, voter=f"{panel_name}_temperature_{candidate_id}",
                scope="calibration_fit", excluded=(k,), target=None,
                fit_ids=expected_inner, fit_prompts=inner_prompts, pred_ids=[], pred_prompts=[],
                seed=SEEDS[0], parents=[*inner_parents, selection_nodes[k]["artifact_sha256"]],
                payload={"inverse_temperature": float(u), "candidate_registry_id": candidate_id},
                metadata={"outer_fold": k, "inner_rows": len(expected_inner),
                          "candidate_registry_id": candidate_id, "expected_external_ids": []},
            )
            panel_calibration_nodes[(k, candidate_id)] = calibration_node
            z_o, y_o, ids_o = _bundle_metrics(candidate["outer"][k])
            index_o = {row_id: i for i, row_id in enumerate(ids_o)}
            fold_ids = official_ids[k]
            z_o = np.stack([z_o[index_o[row_id]] for row_id in fold_ids])
            y_o = _labels_to_indices(outer_labels_canonical[k])
            if len(y_o) != len(fold_ids):
                raise ValueError("outer labels must align with authoritative outer IDs")
            outer_tables.append((z_o, y_o, fold_ids))
        roster_ids = [str(candidate["registry_id"]) for candidate in roster]
        raw_logits = [table[0] for table in outer_tables]
        temp_probs = _pool_voter_logits(raw_logits, temperatures)
        raw_probs = _pool_voter_logits(raw_logits, [1.0] * len(roster))
        best_position = min(range(len(roster)), key=lambda i: (
            -_prompt_metrics(inner_tables[i][0], inner_tables[i][1])["hits"],
            _prompt_metrics(inner_tables[i][0], inner_tables[i][1])["log_loss"], roster_ids[i]))
        best_single = softmax(raw_logits[best_position] * temperatures[best_position])
        loo_temp: dict[str, np.ndarray] = {}
        loo_raw: dict[str, np.ndarray] = {}
        for omitted, registry_id in enumerate(roster_ids):
            keep = [index for index in range(len(roster)) if index != omitted]
            if not keep:
                continue
            loo_temp[registry_id] = _pool_voter_logits([raw_logits[i] for i in keep], [temperatures[i] for i in keep])
            loo_raw[registry_id] = _pool_voter_logits([raw_logits[i] for i in keep], [1.0] * len(keep))
        y_outer = outer_tables[0][1]
        per_fold[k] = {
            "registry_ids": roster_ids, "inverse_temperatures": temperatures,
            raw_predictor_name: raw_probs, temp_predictor_name: temp_probs,
            "loo_raw": loo_raw, "loo_temp": loo_temp,
            "best_single_registry_id": roster_ids[best_position], "best_single_temp": best_single,
            "metrics": {
                "raw": _probability_metrics(raw_probs, y_outer),
                "temp": _probability_metrics(temp_probs, y_outer),
                "best_single_temp": _probability_metrics(best_single, y_outer),
            },
            "inner_selected_raw_metrics": [
                _prompt_metrics(table[0], table[1]) for table in inner_tables
            ],
            "outer_ids": outer_tables[0][2],
        }
        outer_ids = list(outer_tables[0][2])

        def add_panel_pool_node(
            node_name: str, probability: np.ndarray, kept_positions: Sequence[int], *, calibrated: bool,
        ) -> str:
            selected_candidates = [roster[position] for position in kept_positions]
            outer_nodes = [outer_prediction_lookup[(k, _candidate_voter(candidate))]
                           for candidate in selected_candidates]
            parent_digests = [selection_nodes[k]["artifact_sha256"],
                              *[node["artifact_sha256"] for node in outer_nodes]]
            if calibrated:
                parent_digests.extend(
                    panel_calibration_nodes[(k, str(candidate["registry_id"]))]["artifact_sha256"]
                    for candidate in selected_candidates
                )
            fit_ids = sorted({row_id for node in outer_nodes for row_id in node["fit_ids"]})
            fit_prompts = sorted({prompt for node in outer_nodes for prompt in node["fit_prompts"]})
            pred_prompts = sorted({prompt for node in outer_nodes for prompt in node["pred_prompts"]})
            official_set = {row_id for values in official_ids.values() for row_id in values}
            expected_external = sorted(set(fit_ids) - official_set)
            node = _new_node(
                panel_dag, voter=node_name, scope="pooled_outer_prediction", excluded=(k,), target=k,
                fit_ids=fit_ids, fit_prompts=fit_prompts, pred_ids=outer_ids,
                pred_prompts=pred_prompts, seed=SEEDS[0], parents=parent_digests,
                payload={"probabilities": probability, "roster": [str(c["registry_id"]) for c in selected_candidates]},
                metadata={"outer_fold": k, "calibrated": calibrated,
                          "expected_external_ids": expected_external},
            )
            return str(node["artifact_sha256"])

        all_positions = list(range(len(roster)))
        add_panel_pool_node(f"{panel_name}_raw", raw_probs, all_positions, calibrated=False)
        add_panel_pool_node(f"{panel_name}_temp", temp_probs, all_positions, calibrated=True)
        for omitted_position, registry_id in enumerate(roster_ids):
            keep_positions = [position for position in all_positions if position != omitted_position]
            add_panel_pool_node(f"{panel_name}_LOO_{registry_id}_raw", loo_raw[registry_id],
                                keep_positions, calibrated=False)
            add_panel_pool_node(f"{panel_name}_LOO_{registry_id}_temp", loo_temp[registry_id],
                                keep_positions, calibrated=True)
        add_panel_pool_node(
            f"{panel_name}_best_single_temp_{roster_ids[best_position]}", best_single,
            [best_position], calibrated=True,
        )
    verify_r09_provenance_dag(panel_dag, official_ids, voters=panel_dag_voters,
                              external_fit_ids=external_fit_ids)
    return {
        "panel_name": panel_name, "roster_size": 4 if four_voter else 3,
        "predictor_names": {"raw": raw_predictor_name, "temp": temp_predictor_name},
        "selections": {k: [str(candidate["registry_id"]) for candidate in selections[k]] for k in range(5)},
        "folds": per_fold, "excluded_from_selection": sorted(_FORBIDDEN_PANEL_IDS),
        "provenance_dag": panel_dag, "provenance_dag_verified": True,
        "scope_tag": contracts.SCOPE_TAG, "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }


def _probability_metrics(probabilities: Any, labels: Any) -> dict[str, float]:
    p = np.asarray(probabilities, dtype=np.float64)
    y = _labels_to_indices(labels)
    if p.shape != (len(y), contracts.NUM_CLASSES) or not np.isfinite(p).all() or np.any(p < 0.0):
        raise ValueError("probabilities must be finite, nonnegative, and aligned")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("probability rows must sum to one")
    return {"hits": float(np.sum(np.argmax(p, axis=1) == y)),
            "log_loss": float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean(dtype=np.float64))}


def _a_candidate_passes_control(candidate: Mapping[str, Any], k: int, expected_ids: Sequence[str]) -> bool:
    control_id = candidate.get("shuffled_control_registry_id")
    if control_id is None:
        return True
    control = candidate.get("candidate_registry", {}).get(str(control_id))
    if control is None:
        return False
    return _candidate_rank(candidate, k, expected_ids)[0] < _candidate_rank(control, k, expected_ids)[0]


def _c_candidate_supported(candidate: Mapping[str, Any], k: int) -> bool:
    if _panel_registry_id(candidate.get("registry_id", "")).startswith("C04"):
        supported = candidate.get("supported_classes_by_pair", {}).get(k, ())
        return bool(supported) and all(len(value) >= 9 for value in supported.values())
    return True


def _choose_fourth(candidates: Sequence[Mapping[str, Any]], k: int, expected_ids: Sequence[str]) -> Mapping[str, Any] | None:
    by_id = {_panel_registry_id(candidate["registry_id"]): candidate for candidate in candidates}
    b01 = by_id.get("B01")
    if b01 is not None and bool(b01.get("eligible", False)) and bool(b01.get("p1_gate_pass", False)) and bool(b01.get("timing_pass", False)) and bool(b01.get("ancestry_pass", True)) and all(
        control in by_id and bool(by_id[control].get("eligible", False)) for control in ("B02", "B03")
    ):
        score = _candidate_rank(b01, k, expected_ids)
        if score[0] < _candidate_rank(by_id["B02"], k, expected_ids)[0] and score[0] < _candidate_rank(by_id["B03"], k, expected_ids)[0]:
            return b01
    c2 = by_id.get("R07-C2")
    if c2 is not None and bool(c2.get("eligible", False)) and bool(c2.get("fresh_pair_fitted", False)):
        return c2
    return None


__all__ = [
    "ARMS", "G_TRACKS", "NO14B_ARM", "PRIMARY_ARM", "ProvenanceDAG", "SEEDS", "WholeSoftNAP",
    "apply_whole_soft_nap", "exclusion_pair_code", "factorial_contrasts",
    "fit_whole_soft_nap_from_complete_tensor", "fit_whole_soft_nap_from_uniform_carrier",
    "pool_fixed_b8_overlay", "run_g_r09_panel", "run_track_d_convergence",
    "matched_initialization_digest", "score_no14b_inference", "seed_schedule", "softmax",
    "verify_r09_provenance_dag", "verify_zero_gate_parity",
]
