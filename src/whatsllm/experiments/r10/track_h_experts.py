"""R10 Track H: flat controls and group-private soft experts.

All fit functions consume the caller's already fitted 296-D carrier. They never
fit or alter carrier geometry, inspect validation labels during optimization,
or open project data. Every model is a deterministic CPU/FP64 full-batch fit.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from whatsllm.experiments.r10 import contracts


INPUT_DIM = 296
N_CLASSES = 18
TRAIN_STEPS = 100
LEARNING_RATE = 0.005
WEIGHT_DECAY = 0.005
PRIMARY_ALPHA = contracts.PRIMARY_ALPHA
SEEDS = (20261207, 20261208)
SCOPE_TAG = contracts.SCOPE_TAG
SUBMISSION_CLEARANCE = contracts.SUBMISSION_CLEARANCE

MAIN_PARTITION: tuple[tuple[str, tuple[int, ...]], ...] = tuple(
    (name, tuple(indices)) for name, indices in contracts.GROUP_INDICES.items()
)
FAMILY_PARTITION: tuple[tuple[str, tuple[int, ...]], ...] = tuple(
    (name, tuple(indices)) for name, indices in contracts.FAMILY_INDICES.items()
)
H04_PARTITION: tuple[tuple[str, tuple[int, ...]], ...] = tuple(
    (f"H04_{position}", tuple(indices))
    for position, indices in enumerate(contracts.H04_PARTITION)
)

ARM_IDS = (
    "R10-H00",
    "R10-H00_linear",
    "R10-H01",
    "R10-H02",
    "R10-H03",
    "R10-H04",
    "R10-H_joint",
)
_ALIASES = {
    "H00": "R10-H00",
    "H00_LINEAR": "R10-H00_linear",
    "H01": "R10-H01",
    "H02": "R10-H02",
    "H03": "R10-H03",
    "H04": "R10-H04",
    "H_JOINT": "R10-H_joint",
}

_EXPECTED_COUNTS: Mapping[str, Mapping[str, int]] = {
    "R10-H00": {"total_trainable": 15453, "active_conditional": 15453},
    "R10-H00_linear": {"total_trainable": 5346, "active_conditional": 5346},
    "R10-H01": {"total_trainable": 6237, "active_conditional": 5346},
    "R10-H02": {"total_trainable": 15453, "active_conditional": 14562},
    "R10-H03": {"total_trainable": 15345, "active_conditional": 13563},
    "R10-H04": {"total_trainable": 15453, "active_conditional": 14562},
    "R10-H_joint": {"total_trainable": 16335, "active_conditional": 14562},
}


def _canonical_arm(arm: str) -> str:
    text = str(arm).strip()
    if text in ARM_IDS:
        return text
    alias = _ALIASES.get(text.upper())
    if alias is None:
        raise ValueError(f"Unknown R10 Track H arm: {text}")
    return alias


def parameter_counts(arm: str) -> dict[str, int]:
    """Return frozen trainable and conditional-path parameter counts."""
    return dict(_EXPECTED_COUNTS[_canonical_arm(arm)])


def _validate_features(values: Any, name: str) -> np.ndarray:
    array = np.asarray(values)
    if (
        array.ndim != 2
        or array.shape[1] != INPUT_DIM
        or array.shape[0] < 1
        or array.dtype.hasobject
        or not np.issubdtype(array.dtype, np.number)
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{name} must be a nonempty finite numeric (N,296) carrier")
    return np.ascontiguousarray(array, dtype=np.float64)


def _labels_to_indices(labels: Sequence[Any]) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("labels must be a nonempty one-dimensional vector")
    if np.issubdtype(values.dtype, np.integer):
        result = values.astype(np.int64, copy=False)
    else:
        try:
            result = np.asarray(
                [contracts.LABEL_TO_INDEX[str(value)] for value in values],
                dtype=np.int64,
            )
        except KeyError as exc:
            raise ValueError("labels must use the frozen canonical class axis") from exc
    if np.any(result < 0) or np.any(result >= N_CLASSES):
        raise ValueError("integer labels must use canonical indices 0..17")
    return result


def compute_d2_weights(
    labels: Sequence[Any], source_groups: Sequence[Any]
) -> np.ndarray:
    """Use the contracts helper for exact per-class Official:External D2 mass."""
    indices = _labels_to_indices(labels)
    if len(source_groups) != len(indices):
        raise ValueError("source groups and labels must align")
    canonical = [contracts.CANONICAL_LABELS[int(index)] for index in indices]
    weights = contracts.compute_d2_class_weights(canonical, source_groups)
    if weights.shape != (len(indices),) or not np.isclose(
        weights.sum(), 1.0, atol=1e-12, rtol=0.0
    ):
        raise FloatingPointError("D2 weights failed their unit-sum invariant")
    return weights


def _partition_for_arm(arm: str) -> tuple[tuple[str, tuple[int, ...]], ...]:
    if arm in {"R10-H00", "R10-H00_linear", "R10-H01", "R10-H02", "R10-H_joint"}:
        return MAIN_PARTITION
    if arm == "R10-H03":
        return FAMILY_PARTITION
    return H04_PARTITION


def _partition_check(partition: Sequence[tuple[str, Sequence[int]]]) -> None:
    names = [name for name, _ in partition]
    roster = [int(index) for _, indices in partition for index in indices]
    if len(set(names)) != len(names) or sorted(roster) != list(range(N_CLASSES)):
        raise ValueError("expert partition must cover the canonical classes exactly once")


def _glorot(
    output_dim: int, input_dim: int, generator: torch.Generator
) -> Tensor:
    bound = float(np.sqrt(6.0 / float(input_dim + output_dim)))
    return torch.empty((output_dim, input_dim), dtype=torch.float64, device="cpu").uniform_(
        -bound, bound, generator=generator
    )


class _Dense(nn.Module):
    def __init__(
        self, input_dim: int, output_dim: int, generator: torch.Generator
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(_glorot(output_dim, input_dim, generator))
        self.bias = nn.Parameter(torch.zeros(output_dim, dtype=torch.float64, device="cpu"))

    def forward(self, values: Tensor) -> Tensor:
        return F.linear(values, self.weight, self.bias)


class _FlatMLP(nn.Module):
    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.hidden = _Dense(INPUT_DIM, 49, generator)
        self.output = _Dense(49, N_CLASSES, generator)

    def forward(self, values: Tensor) -> Tensor:
        return self.output(F.gelu(self.hidden(values), approximate="none"))

    def matrix_parameters(self) -> tuple[Tensor, ...]:
        return (self.hidden.weight, self.output.weight)


class _FlatLinear(nn.Module):
    def __init__(self, generator: torch.Generator) -> None:
        super().__init__()
        self.output = _Dense(INPUT_DIM, N_CLASSES, generator)

    def forward(self, values: Tensor) -> Tensor:
        return self.output(values)

    def matrix_parameters(self) -> tuple[Tensor, ...]:
        return (self.output.weight,)


class _LinearExpert(nn.Module):
    def __init__(
        self, output_dim: int, generator: torch.Generator
    ) -> None:
        super().__init__()
        self.output = _Dense(INPUT_DIM, output_dim, generator)

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor | None]:
        return self.output(values), None

    def matrix_parameters(self) -> tuple[Tensor, ...]:
        return (self.output.weight,)


class _PrivateExpert(nn.Module):
    def __init__(
        self,
        output_dim: int,
        hidden_dim: int,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim == 0:
            if self.output_dim != 1:
                raise ValueError("only singleton experts may have zero hidden width")
            self.register_parameter("U", None)
            self.register_parameter("a", None)
            self.register_parameter("W", None)
            self.register_parameter("b", None)
        else:
            self.U = nn.Parameter(_glorot(hidden_dim, INPUT_DIM, generator))
            self.a = nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float64, device="cpu"))
            self.W = nn.Parameter(_glorot(output_dim, hidden_dim, generator))
            self.b = nn.Parameter(torch.zeros(output_dim, dtype=torch.float64, device="cpu"))

    def forward(self, values: Tensor) -> tuple[Tensor, Tensor | None]:
        if self.hidden_dim == 0:
            return torch.zeros((len(values), 1), dtype=values.dtype, device=values.device), None
        hidden = F.gelu(F.linear(values, self.U, self.a), approximate="none")
        return F.linear(hidden, self.W, self.b), hidden

    def matrix_parameters(self) -> tuple[Tensor, ...]:
        if self.hidden_dim == 0:
            return ()
        return (self.U, self.W)


class _ExpertModel(nn.Module):
    def __init__(
        self,
        partition: tuple[tuple[str, tuple[int, ...]], ...],
        *,
        kind: str,
        hidden_dims: Sequence[int] | None,
        joint: bool,
        generator: torch.Generator,
    ) -> None:
        super().__init__()
        _partition_check(partition)
        self.partition = partition
        self.kind = str(kind)
        self.router = _Dense(INPUT_DIM, len(partition), generator)
        if hidden_dims is None:
            hidden_dims = (0,) * len(partition)
        if len(hidden_dims) != len(partition):
            raise ValueError("one hidden width is required for each expert")
        experts: list[nn.Module] = []
        for (_name, indices), hidden_dim in zip(partition, hidden_dims, strict=True):
            if self.kind == "linear":
                experts.append(_LinearExpert(len(indices), generator))
            else:
                experts.append(_PrivateExpert(len(indices), int(hidden_dim), generator))
        self.experts = nn.ModuleList(experts)
        self.flat_aux = (
            _Dense(sum(int(width) for width in hidden_dims), N_CLASSES, generator)
            if joint
            else None
        )

    def forward_details(
        self, values: Tensor
    ) -> tuple[Tensor, list[Tensor], list[Tensor | None], Tensor | None]:
        router_logits = self.router(values)
        local_logits: list[Tensor] = []
        hidden_values: list[Tensor | None] = []
        for expert in self.experts:
            local, hidden = expert(values)
            local_logits.append(local)
            hidden_values.append(hidden)
        auxiliary = None
        if self.flat_aux is not None:
            auxiliary = self.flat_aux(torch.cat([value for value in hidden_values if value is not None], dim=1))
        return router_logits, local_logits, hidden_values, auxiliary

    def matrix_parameters(self) -> tuple[Tensor, ...]:
        matrices: list[Tensor] = [self.router.weight]
        for expert in self.experts:
            matrices.extend(expert.matrix_parameters())
        if self.flat_aux is not None:
            matrices.append(self.flat_aux.weight)
        return tuple(matrices)


@dataclass(frozen=True)
class HArmFit:
    """A fitted seed ensemble and training-only provenance for one Track H arm."""

    arm: str
    members: tuple[nn.Module, ...]
    seeds: tuple[int, ...]
    exclusion_folds: tuple[int, ...]
    scope: str
    split_code: int
    partition: tuple[tuple[str, tuple[int, ...]], ...]
    train_rows: int
    fit_sha256: str
    seed_sha256: tuple[str, ...]
    d2_class_mass: tuple[float, ...]
    d2_source_mass: tuple[tuple[str, float, float], ...]

    @property
    def parameter_counts(self) -> dict[str, int]:
        return parameter_counts(self.arm)

    @property
    def fit_artifacts(self) -> dict[str, Any]:
        producer_suffix = "H02" if self.arm == "R10-H02" else self.arm[4:]
        return {
            "producer": f"r10.track_h_experts.{producer_suffix}",
            "sha256": self.fit_sha256,
            "weights_sha256": self.fit_sha256,
            "format": "torch_state_dict_tensor_bytes_v1",
            "seed_weights_sha256": [
                {"seed": int(seed), "sha256": digest}
                for seed, digest in zip(self.seeds, self.seed_sha256, strict=True)
            ],
            "parameter_counts": self.parameter_counts,
        }

    @property
    def training_metadata(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "scope": self.scope,
            "exclusion_folds": [int(value) for value in self.exclusion_folds],
            "split_code": int(self.split_code),
            "train_rows": int(self.train_rows),
            "feature_dim": INPUT_DIM,
            "seeds": [int(value) for value in self.seeds],
            "training_steps_per_seed": TRAIN_STEPS,
            "partition": {
                name: [int(index) for index in indices]
                for name, indices in self.partition
            },
            "d2_class_mass": [float(value) for value in self.d2_class_mass],
            "d2_source_mass": {
                label: {"official": float(official), "external": float(external)}
                for label, official, external in self.d2_source_mass
            },
            "fit_weights_sha256": self.fit_sha256,
            "scope_tag": SCOPE_TAG,
            "submission_clearance": SUBMISSION_CLEARANCE,
        }


def _weights_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    digest.update(b"r10-track-h-torch-state-dict-v1\0")
    for name, tensor in model.state_dict().items():
        value = tensor.detach().to(device="cpu").contiguous().numpy()
        digest.update(name.encode("utf-8"))
        digest.update(value.dtype.str.encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def _ensemble_digest(models: Sequence[nn.Module], seeds: Sequence[int]) -> tuple[str, tuple[str, ...]]:
    per_seed = tuple(_weights_digest(model) for model in models)
    digest = hashlib.sha256()
    digest.update(b"r10-track-h-seed-ensemble-v1\0")
    for seed, model in zip(seeds, models, strict=True):
        digest.update(int(seed).to_bytes(8, "little", signed=True))
        for name, tensor in model.state_dict().items():
            value = tensor.detach().to(device="cpu").contiguous().numpy()
            digest.update(name.encode("utf-8"))
            digest.update(value.dtype.str.encode("ascii"))
            digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
            digest.update(memoryview(value).cast("B"))
    return digest.hexdigest(), per_seed


def _seed_for_model(arm: str, seed: int, partition: tuple[tuple[str, tuple[int, ...]], ...]) -> nn.Module:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    if arm == "R10-H00":
        return _FlatMLP(generator).to(dtype=torch.float64, device="cpu")
    if arm == "R10-H00_linear":
        return _FlatLinear(generator).to(dtype=torch.float64, device="cpu")
    if arm == "R10-H01":
        model = _ExpertModel(
            partition,
            kind="linear",
            hidden_dims=None,
            joint=False,
            generator=generator,
        )
    elif arm in {"R10-H02", "R10-H04", "R10-H_joint"}:
        model = _ExpertModel(
            partition,
            kind="private",
            hidden_dims=(16, 16, 16),
            joint=arm == "R10-H_joint",
            generator=generator,
        )
    elif arm == "R10-H03":
        model = _ExpertModel(
            partition,
            kind="private",
            hidden_dims=(12, 10, 11, 12, 0, 0),
            joint=False,
            generator=generator,
        )
    else:
        raise ValueError(f"Unsupported R10 Track H arm: {arm}")
    return model.to(dtype=torch.float64, device="cpu")


def _d2_audit(
    labels: np.ndarray, source_groups: Sequence[Any], weights: np.ndarray
) -> tuple[tuple[float, ...], tuple[tuple[str, float, float], ...]]:
    source = np.asarray(
        [
            "official"
            if str(value).casefold() == "official"
            else "external"
            if str(value).casefold() in {"p1", "p2", "external", "combined_external"}
            else str(value).casefold()
            for value in source_groups
        ],
        dtype=object,
    )
    class_mass = tuple(float(weights[labels == index].sum()) for index in range(N_CLASSES))
    source_mass = []
    for index, label in enumerate(contracts.CANONICAL_LABELS):
        mask = labels == index
        source_mass.append(
            (
                str(label),
                float(weights[mask & (source == "official")].sum()),
                float(weights[mask & (source == "external")].sum()),
            )
        )
    return class_mass, tuple(source_mass)


def _fit_one_seed(
    arm: str,
    partition: tuple[tuple[str, tuple[int, ...]], ...],
    z: np.ndarray,
    labels: np.ndarray,
    weights: np.ndarray,
    seed: int,
) -> nn.Module:
    model = _seed_for_model(arm, seed, partition)
    x = torch.as_tensor(z, dtype=torch.float64, device="cpu")
    y = torch.as_tensor(labels, dtype=torch.long, device="cpu")
    t = torch.tensor(weights.copy(), dtype=torch.float64, device="cpu")
    rows = torch.arange(len(labels), dtype=torch.long, device="cpu")
    class_to_part = np.empty(N_CLASSES, dtype=np.int64)
    class_to_local = np.empty(N_CLASSES, dtype=np.int64)
    for part_index, (_name, class_indices) in enumerate(partition):
        for local_index, class_index in enumerate(class_indices):
            class_to_part[class_index] = part_index
            class_to_local[class_index] = local_index
    part_targets = torch.as_tensor(class_to_part[labels], dtype=torch.long, device="cpu")
    local_targets = torch.as_tensor(class_to_local[labels], dtype=torch.long, device="cpu")
    groups = [torch.as_tensor(indices, dtype=torch.long, device="cpu") for _, indices in partition]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8
    )
    for _step in range(TRAIN_STEPS):
        optimizer.zero_grad(set_to_none=True)
        if isinstance(model, (_FlatMLP, _FlatLinear)):
            logits = model(x)
            loss = -(t * F.log_softmax(logits, dim=1)[rows, y]).sum()
        else:
            router_logits, local_logits, _hidden, auxiliary_logits = model.forward_details(x)
            router_log_probs = F.log_softmax(router_logits, dim=1)
            loss_group = -(t * router_log_probs[rows, part_targets]).sum()
            loss_conditional = torch.zeros((), dtype=torch.float64, device="cpu")
            for part_index, indices in enumerate(groups):
                mask = part_targets == part_index
                if len(indices) == 1:
                    continue
                local_log_probs = F.log_softmax(local_logits[part_index], dim=1)
                group_prior = float(len(indices)) / float(N_CLASSES)
                local_loss = -(
                    t[mask]
                    / group_prior
                    * local_log_probs[mask, local_targets[mask]]
                ).sum()
                loss_conditional = loss_conditional + group_prior * local_loss
            loss = loss_group + loss_conditional
            if arm == "R10-H_joint":
                if auxiliary_logits is None:
                    raise RuntimeError("H_joint auxiliary flat logits are missing")
                loss_flat = -(t * F.log_softmax(auxiliary_logits, dim=1)[rows, y]).sum()
                loss = loss_flat + loss
        matrix_params = model.matrix_parameters()
        penalty = torch.zeros((), dtype=torch.float64, device="cpu")
        for matrix in matrix_params:
            penalty = penalty + matrix.square().sum()
        loss = loss + (WEIGHT_DECAY / 2.0) * penalty
        if not torch.isfinite(loss):
            raise FloatingPointError("Track H objective became non-finite")
        loss.backward()
        optimizer.step()
    model.eval()
    actual_parameters = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    expected_parameters = parameter_counts(arm)["total_trainable"]
    if actual_parameters != expected_parameters:
        raise AssertionError(
            f"{arm} parameter count {actual_parameters} does not match {expected_parameters}"
        )
    return model


def fit_h_arm(
    z_train: Any,
    y_train: Sequence[Any],
    source_groups: Sequence[Any],
    arm: str,
    *,
    exclusion_folds: Sequence[int] = (0,),
    scope: str = "outer",
) -> HArmFit:
    """Fit one frozen Track H arm on a shared caller-supplied 296-D carrier.

    No validation features, labels, anchors, IDs, or fold summaries enter this
    function. The default performs both frozen seeds and exactly 100 updates per
    seed. For inner pairs pass the two excluded fold IDs and ``scope="inner"``.
    """
    canonical_arm = _canonical_arm(arm)
    z = _validate_features(z_train, "z_train")
    labels = _labels_to_indices(y_train)
    if len(labels) != len(z):
        raise ValueError("z_train and y_train row counts disagree")
    if len(source_groups) != len(labels):
        raise ValueError("source_groups and y_train row counts disagree")
    weights = compute_d2_weights(y_train, source_groups)
    partition = _partition_for_arm(canonical_arm)
    _partition_check(partition)
    fold_tuple = tuple(sorted({int(value) for value in exclusion_folds}))
    split_code = contracts.exclusion_code(fold_tuple, scope=str(scope))
    seeds = tuple(int(seed) + 10 * split_code for seed in SEEDS)
    members = tuple(
        _fit_one_seed(canonical_arm, partition, z, labels, weights, seed)
        for seed in seeds
    )
    fit_digest, seed_digests = _ensemble_digest(members, seeds)
    class_mass, source_mass = _d2_audit(labels, source_groups, weights)
    if not np.allclose(class_mass, np.full(N_CLASSES, 1.0 / N_CLASSES), atol=1e-12, rtol=0.0):
        raise AssertionError("D2 weights do not assign exactly equal mass to all classes")
    return HArmFit(
        arm=canonical_arm,
        members=members,
        seeds=seeds,
        exclusion_folds=fold_tuple,
        scope=str(scope),
        split_code=split_code,
        partition=partition,
        train_rows=len(labels),
        fit_sha256=fit_digest,
        seed_sha256=seed_digests,
        d2_class_mass=class_mass,
        d2_source_mass=source_mass,
    )


def _softmax(values: np.ndarray) -> np.ndarray:
    logits = np.asarray(values, dtype=np.float64)
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _one_model_prediction(
    model: nn.Module,
    arm: str,
    partition: tuple[tuple[str, tuple[int, ...]], ...],
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    x = torch.as_tensor(z, dtype=torch.float64, device="cpu")
    with torch.inference_mode():
        if isinstance(model, (_FlatMLP, _FlatLinear)):
            logits = model(x).cpu().numpy()
            probabilities = _softmax(logits)
            router = contracts.aggregate_probabilities(probabilities, contracts.GROUP_INDICES)
            conditional = {}
            for name, indices in partition:
                ix = np.asarray(indices, dtype=np.int64)
                local = probabilities[:, ix]
                conditional[name] = local / local.sum(axis=1, keepdims=True)
            return probabilities, router, conditional
        router_logits, local_logits, _hidden, _auxiliary = model.forward_details(x)
        router = _softmax(router_logits.cpu().numpy())
        probabilities = np.zeros((len(z), N_CLASSES), dtype=np.float64)
        conditional: dict[str, np.ndarray] = {}
        for part_index, (name, indices) in enumerate(partition):
            local = _softmax(local_logits[part_index].cpu().numpy())
            ix = np.asarray(indices, dtype=np.int64)
            conditional[name] = local
            probabilities[:, ix] = router[:, part_index : part_index + 1] * local
        return probabilities, router, conditional


def predict_h_arm(
    fit: HArmFit,
    z: Any,
    *,
    anchor_probabilities: Any | None = None,
    alpha: float = PRIMARY_ALPHA,
) -> dict[str, Any]:
    """Predict row-wise; average seed probabilities and conditionals arithmetically."""
    if not isinstance(fit, HArmFit):
        raise TypeError("fit must be the HArmFit returned by fit_h_arm")
    features = _validate_features(z, "z")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    per_seed = [
        _one_model_prediction(model, fit.arm, fit.partition, features)
        for model in fit.members
    ]
    probabilities = np.mean([item[0] for item in per_seed], axis=0, dtype=np.float64)
    router = np.mean([item[1] for item in per_seed], axis=0, dtype=np.float64)
    conditionals = {
        name: np.mean([item[2][name] for item in per_seed], axis=0, dtype=np.float64)
        for name, _indices in fit.partition
    }
    row_sums = probabilities.sum(axis=1)
    if not np.isfinite(probabilities).all() or (probabilities < 0.0).any():
        raise FloatingPointError("Track H emitted invalid probabilities")
    if not np.allclose(row_sums, 1.0, atol=1e-12, rtol=0.0):
        raise FloatingPointError("Track H probabilities are not normalized")
    output: dict[str, Any] = {
        "logits": np.log(np.maximum(probabilities, 1e-300)),
        "probabilities": probabilities,
        "router_probabilities": router,
        "group_conditional_probabilities": conditionals,
        "conditional_probabilities": None,
        "fit_artifacts": fit.fit_artifacts,
        "parameter_counts": fit.parameter_counts,
        "metadata": fit.training_metadata,
    }
    if anchor_probabilities is not None:
        anchor = _validate_probability_matrix(anchor_probabilities, len(features), "anchor_probabilities")
        output["conditional_probabilities"] = blend_conditionals(
            anchor, conditionals, fit.partition, alpha=alpha
        )
    return output


def _validate_probability_matrix(values: Any, rows: int, name: str) -> np.ndarray:
    probabilities = np.asarray(values, dtype=np.float64)
    if (
        probabilities.shape != (rows, N_CLASSES)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0.0).any()
        or (probabilities.sum(axis=1) <= 0.0).any()
        or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-10, rtol=0.0)
    ):
        raise ValueError(f"{name} must be finite, nonnegative, normalized (N,18) probabilities")
    return probabilities


def blend_conditionals(
    anchor_probabilities: Any,
    private_conditionals: Mapping[str, Any],
    partition: Sequence[tuple[str, Sequence[int]]] = MAIN_PARTITION,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> np.ndarray:
    """Geometric conditional blend that exactly retains each partition mass."""
    anchor = np.asarray(anchor_probabilities, dtype=np.float64)
    _partition_check(partition)
    if (
        anchor.ndim != 2
        or anchor.shape[1] != N_CLASSES
        or not np.isfinite(anchor).all()
        or (anchor < 0.0).any()
        or not np.allclose(anchor.sum(axis=1), 1.0, atol=1e-10, rtol=0.0)
    ):
        raise ValueError("anchor probabilities must be finite normalized (N,18) values")
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be in [0,1]")
    if float(alpha) == 0.0:
        return anchor.copy()
    output = np.zeros_like(anchor)
    if set(private_conditionals) != {name for name, _ in partition}:
        raise ValueError("conditional head names must match the selected partition")
    for name, indices in partition:
        ix = np.asarray(indices, dtype=np.int64)
        mass = anchor[:, ix].sum(axis=1, keepdims=True)
        private = np.asarray(private_conditionals[name], dtype=np.float64)
        if (
            private.shape != (len(anchor), len(ix))
            or not np.isfinite(private).all()
            or (private < 0.0).any()
            or not np.allclose(private.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
        ):
            raise ValueError(f"{name} conditional probabilities are invalid")
        if len(ix) == 1:
            blended = np.ones_like(private)
        elif float(alpha) == 1.0:
            blended = private / private.sum(axis=1, keepdims=True)
        else:
            anchor_conditional = np.divide(
                anchor[:, ix], mass, out=np.zeros_like(anchor[:, ix]), where=mass > 0.0
            )
            log_anchor = np.log(np.maximum(anchor_conditional, 1e-300))
            log_private = np.log(np.maximum(private, 1e-300))
            logits = (1.0 - float(alpha)) * log_anchor + float(alpha) * log_private
            blended = _softmax(logits)
        output[:, ix] = mass * blended
    return output


def _align_anchor_by_id(
    probabilities: Any,
    validation_ids: Sequence[Any] | None,
    anchor_ids: Sequence[Any] | None,
    anchor_model: str,
) -> tuple[np.ndarray, str]:
    if isinstance(probabilities, pd.DataFrame):
        required = {"id", "model", *(f"prob_{label}" for label in contracts.CANONICAL_LABELS)}
        if not required.issubset(probabilities.columns):
            raise ValueError("anchor frame must include IDs, model, and canonical probabilities")
        frame_models = set(probabilities["model"].astype(str))
        if frame_models != {"r08_Row10_B8"}:
            raise ValueError("conditional H02 requires frozen r08_Row10_B8 anchor rows")
        frame_ids = probabilities["id"].astype(str).tolist()
        if anchor_ids is not None and [str(value) for value in anchor_ids] != frame_ids:
            raise ValueError("explicit anchor IDs disagree with the anchor frame order")
        anchor_ids = frame_ids
        probabilities = probabilities[
            [f"prob_{label}" for label in contracts.CANONICAL_LABELS]
        ].to_numpy(dtype=np.float64)
    if str(anchor_model) != "r08_Row10_B8":
        raise ValueError("conditional H02 requires the frozen r08_Row10_B8 anchor")
    if validation_ids is None or anchor_ids is None:
        raise ValueError("anchor and validation IDs are required for canonical ID alignment")
    val_ids = [str(value) for value in validation_ids]
    base_ids = [str(value) for value in anchor_ids]
    if len(set(val_ids)) != len(val_ids) or len(set(base_ids)) != len(base_ids):
        raise ValueError("validation and anchor IDs must be unique")
    if set(val_ids) != set(base_ids):
        raise ValueError("anchor IDs must exactly cover the validation Dev IDs")
    anchor = _validate_probability_matrix(probabilities, len(base_ids), "anchor probabilities")
    positions = {value: index for index, value in enumerate(base_ids)}
    aligned = anchor[np.asarray([positions[value] for value in val_ids], dtype=np.int64)]
    return aligned, _ids_sha256(val_ids)


def _ids_sha256(values: Sequence[Any]) -> str:
    digest = hashlib.sha256()
    for value in values:
        encoded = str(value).encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)
    return digest.hexdigest()


def fit_predict_h_arm_split(
    z_train: Any,
    z_val: Any,
    y_train: Sequence[Any],
    source_groups: Sequence[Any],
    arm: str,
    *,
    anchor_probabilities: Any | None = None,
    anchor_ids: Sequence[Any] | None = None,
    anchor_model: str = "r08_Row10_B8",
    train_ids: Sequence[Any] | None = None,
    val_ids: Sequence[Any] | None = None,
    y_val: Sequence[Any] | None = None,
    exclusion_folds: Sequence[int] = (0,),
    scope: str = "outer",
    alpha: float = PRIMARY_ALPHA,
    carrier_sha256: str | None = None,
) -> dict[str, Any]:
    """Fit and predict one arm while preserving a single split's shared carrier."""
    train = _validate_features(z_train, "z_train")
    validation = _validate_features(z_val, "z_val")
    if train.shape[1] != validation.shape[1]:
        raise ValueError("training and validation carrier widths disagree")
    if train_ids is not None and len(train_ids) != len(train):
        raise ValueError("train_ids and z_train row counts disagree")
    if val_ids is not None and len(val_ids) != len(validation):
        raise ValueError("val_ids and z_val row counts disagree")
    fit = fit_h_arm(
        train,
        y_train,
        source_groups,
        arm,
        exclusion_folds=exclusion_folds,
        scope=scope,
    )
    aligned_anchor = None
    anchor_id_sha256 = None
    if anchor_probabilities is not None:
        aligned_anchor, anchor_id_sha256 = _align_anchor_by_id(
            anchor_probabilities, val_ids, anchor_ids, anchor_model
        )
    output = predict_h_arm(fit, validation, anchor_probabilities=aligned_anchor, alpha=alpha)
    metadata = dict(output["metadata"])
    metadata.update(
        {
            "validation_rows": int(len(validation)),
            "prediction_logits": "log_arithmetic_mean_probabilities",
            "carrier_sha256": None if carrier_sha256 is None else str(carrier_sha256),
            "train_id_sha256": None if train_ids is None else _ids_sha256(train_ids),
            "validation_id_sha256": None if val_ids is None else _ids_sha256(val_ids),
            "anchor_id_sha256": anchor_id_sha256,
            "anchor_alignment": "canonical_id_reindex" if aligned_anchor is not None else None,
            "anchor_model": str(anchor_model) if aligned_anchor is not None else None,
            "alpha": float(alpha) if aligned_anchor is not None else None,
            "scope_tag": SCOPE_TAG,
            "submission_clearance": SUBMISSION_CLEARANCE,
        }
    )
    output["metadata"] = metadata
    if not _json_safe(metadata) or not _json_safe(output["fit_artifacts"]):
        raise ValueError("split metadata and fit artifacts must be JSON-safe")
    if y_val is not None:
        labels = _labels_to_indices(y_val)
        if len(labels) != len(validation):
            raise ValueError("y_val and z_val row counts disagree")
        output["diagnostics"] = group_diagnostics(
            labels,
            output["probabilities"],
            router_probabilities=output["router_probabilities"],
            router_partition=fit.partition,
        )
        output["diagnostics"]["parameter_counts"] = fit.parameter_counts
        if output["conditional_probabilities"] is not None:
            output["conditional_diagnostics"] = group_diagnostics(
                labels,
                output["conditional_probabilities"],
                router_probabilities=output["router_probabilities"],
                router_partition=fit.partition,
            )
            output["conditional_diagnostics"]["parameter_counts"] = fit.parameter_counts
    else:
        output["diagnostics"] = None
    return output


def fit_predict_h02_split(
    z_train: Any,
    z_val: Any,
    y_train: Sequence[Any],
    source_groups: Sequence[Any],
    *,
    anchor_probabilities: Any | None = None,
    anchor_ids: Sequence[Any] | None = None,
    anchor_model: str = "r08_Row10_B8",
    train_ids: Sequence[Any] | None = None,
    val_ids: Sequence[Any] | None = None,
    y_val: Sequence[Any] | None = None,
    exclusion_folds: Sequence[int] = (0,),
    scope: str = "outer",
    alpha: float = PRIMARY_ALPHA,
    carrier_sha256: str | None = None,
) -> dict[str, Any]:
    """F03 lineage hook for fresh H02 inner-pair and outer-fold fits.

    Anchor rows are reindexed by their canonical Dev IDs. ``logits`` are the
    log of the arithmetic two-seed standalone mean, so softmax(logits) equals
    the returned standalone ``probabilities``. Validation labels are accepted
    only for post-fit diagnostics and never enter fit_h_arm.
    """
    output = fit_predict_h_arm_split(
        z_train,
        z_val,
        y_train,
        source_groups,
        "R10-H02",
        anchor_probabilities=anchor_probabilities,
        anchor_ids=anchor_ids,
        anchor_model=anchor_model,
        train_ids=train_ids,
        val_ids=val_ids,
        y_val=y_val,
        exclusion_folds=exclusion_folds,
        scope=scope,
        alpha=alpha,
        carrier_sha256=carrier_sha256,
    )
    output["fit_artifacts"] = {
        **output["fit_artifacts"],
        "producer": "r10.track_h_experts.H02",
    }
    return output


def fit_predict_h_arms_split(
    z_train: Any,
    z_val: Any,
    y_train: Sequence[Any],
    source_groups: Sequence[Any],
    *,
    arms: Sequence[str] = ARM_IDS,
    anchor_probabilities: Any | None = None,
    anchor_ids: Sequence[Any] | None = None,
    anchor_model: str = "r08_Row10_B8",
    train_ids: Sequence[Any] | None = None,
    val_ids: Sequence[Any] | None = None,
    y_val: Sequence[Any] | None = None,
    exclusion_folds: Sequence[int] = (0,),
    scope: str = "outer",
    alpha: float = PRIMARY_ALPHA,
    carrier_sha256: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fit multiple arms against the exact same supplied carrier arrays."""
    train = _validate_features(z_train, "z_train")
    validation = _validate_features(z_val, "z_val")
    if train.shape[1] != validation.shape[1]:
        raise ValueError("training and validation carrier widths disagree")
    requested = tuple(_canonical_arm(value) for value in arms)
    if len(set(requested)) != len(requested):
        raise ValueError("each requested Track H arm may appear once")
    results = {}
    for arm in requested:
        results[arm] = fit_predict_h_arm_split(
            train,
            validation,
            y_train,
            source_groups,
            arm,
            anchor_probabilities=anchor_probabilities,
            anchor_ids=anchor_ids,
            anchor_model=anchor_model,
            train_ids=train_ids,
            val_ids=val_ids,
            y_val=y_val,
            exclusion_folds=exclusion_folds,
            scope=scope,
            alpha=alpha,
            carrier_sha256=carrier_sha256,
        )
    return results


def _group_of_class(index: int) -> int:
    for position, (_name, indices) in enumerate(MAIN_PARTITION):
        if int(index) in indices:
            return position
    raise ValueError("canonical label is absent from the main group partition")


def group_diagnostics(
    y_true: Sequence[Any],
    probabilities: Any,
    *,
    router_probabilities: Any | None = None,
    router_partition: Sequence[tuple[str, Sequence[int]]] | None = None,
) -> dict[str, Any]:
    """Return both taxonomy accuracies and explicit oracle denominators."""
    labels = _labels_to_indices(y_true)
    probs = _validate_probability_matrix(probabilities, len(labels), "probabilities")
    fine_prediction = np.argmax(probs, axis=1)
    true_groups = np.asarray([_group_of_class(int(index)) for index in labels], dtype=np.int64)
    mapped_groups = np.asarray([_group_of_class(int(index)) for index in fine_prediction], dtype=np.int64)
    group_probs = contracts.aggregate_probabilities(probs, contracts.GROUP_INDICES)
    sum_predictions = np.argmax(group_probs, axis=1)
    mapped_accuracy = float(np.mean(mapped_groups == true_groups))
    sum_accuracy = float(np.mean(sum_predictions == true_groups))

    def taxonomy_summary(
        targets: np.ndarray, mapped: np.ndarray, summed: np.ndarray, size: int
    ) -> tuple[list[list[int]], list[list[int]], float, float]:
        mapped_confusion = np.zeros((size, size), dtype=np.int64)
        summed_confusion = np.zeros((size, size), dtype=np.int64)
        for truth, prediction in zip(targets, mapped, strict=True):
            mapped_confusion[int(truth), int(prediction)] += 1
        for truth, prediction in zip(targets, summed, strict=True):
            summed_confusion[int(truth), int(prediction)] += 1
        denominator = mapped_confusion.sum(axis=1)
        mapped_recalls = np.divide(
            np.diag(mapped_confusion),
            denominator,
            out=np.zeros(size, dtype=np.float64),
            where=denominator > 0,
        )
        denominator = summed_confusion.sum(axis=1)
        summed_recalls = np.divide(
            np.diag(summed_confusion),
            denominator,
            out=np.zeros(size, dtype=np.float64),
            where=denominator > 0,
        )
        return (
            mapped_confusion.tolist(),
            summed_confusion.tolist(),
            float(mapped_recalls.mean()),
            float(summed_recalls.mean()),
        )

    mapped_group_confusion, summed_group_confusion, mapped_group_macro, summed_group_macro = taxonomy_summary(
        true_groups, mapped_groups, sum_predictions, len(MAIN_PARTITION)
    )
    per_group: dict[str, Any] = {}
    for position, (name, class_indices) in enumerate(MAIN_PARTITION):
        group_rows = true_groups == position
        all_denominator = int(group_rows.sum())
        within_prediction = np.argmax(probs[:, np.asarray(class_indices, dtype=np.int64)], axis=1)
        within_classes = np.asarray(class_indices, dtype=np.int64)[within_prediction]
        all_numerator = int(np.sum(group_rows & (within_classes == labels)))
        recall = float(all_numerator / all_denominator) if all_denominator else None
        routed_rows = group_rows & (sum_predictions == position)
        routed_denominator = int(routed_rows.sum())
        routed_numerator = int(np.sum(routed_rows & (within_classes == labels)))
        per_group[name] = {
            "all_true_group_rows": {
                "numerator": all_numerator,
                "denominator": all_denominator,
                "accuracy": recall,
            },
            "correctly_routed_rows": {
                "numerator": routed_numerator,
                "denominator": routed_denominator,
                "accuracy": (
                    float(routed_numerator / routed_denominator)
                    if routed_denominator
                    else None
                ),
            },
        }
    family_true = np.asarray(
        [
            next(
                position
                for position, (_name, indices) in enumerate(FAMILY_PARTITION)
                if int(index) in indices
            )
            for index in labels
        ],
        dtype=np.int64,
    )
    family_pred = np.asarray(
        [
            next(
                position
                for position, (_name, indices) in enumerate(FAMILY_PARTITION)
                if int(index) in indices
            )
            for index in fine_prediction
        ],
        dtype=np.int64,
    )
    family_probs = contracts.aggregate_probabilities(probs, contracts.FAMILY_INDICES)
    family_sum_pred = np.argmax(family_probs, axis=1)
    (
        mapped_family_confusion,
        summed_family_confusion,
        mapped_family_macro,
        summed_family_macro,
    ) = taxonomy_summary(
        family_true, family_pred, family_sum_pred, len(FAMILY_PARTITION)
    )
    result: dict[str, Any] = {
        "mapped_group_accuracy": mapped_accuracy,
        "sum_prob_group_accuracy": sum_accuracy,
        "mapped_group_macro_recall": mapped_group_macro,
        "sum_prob_group_macro_recall": summed_group_macro,
        "three_group_macro_recall": summed_group_macro,
        "mapped_group_confusion": mapped_group_confusion,
        "sum_prob_group_confusion": summed_group_confusion,
        "six_family_accuracy": float(np.mean(family_pred == family_true)),
        "six_family_sum_prob_accuracy": float(np.mean(family_sum_pred == family_true)),
        "mapped_family_macro_recall": mapped_family_macro,
        "sum_prob_family_macro_recall": summed_family_macro,
        "mapped_family_confusion": mapped_family_confusion,
        "sum_prob_family_confusion": summed_family_confusion,
        "family_mass": {
            name: family_probs[:, position].astype(float).tolist()
            for position, (name, _indices) in enumerate(FAMILY_PARTITION)
        },
        "oracle_within_group_accuracy": {
            "all_true_group_rows": {
                "numerator": int(sum(item["all_true_group_rows"]["numerator"] for item in per_group.values())),
                "denominator": int(sum(item["all_true_group_rows"]["denominator"] for item in per_group.values())),
                "accuracy": float(
                    sum(item["all_true_group_rows"]["numerator"] for item in per_group.values())
                    / max(1, sum(item["all_true_group_rows"]["denominator"] for item in per_group.values()))
                ),
            },
            "correctly_routed_rows": {
                "numerator": int(sum(item["correctly_routed_rows"]["numerator"] for item in per_group.values())),
                "denominator": int(sum(item["correctly_routed_rows"]["denominator"] for item in per_group.values())),
                "accuracy": (
                    float(
                        sum(item["correctly_routed_rows"]["numerator"] for item in per_group.values())
                        / sum(item["correctly_routed_rows"]["denominator"] for item in per_group.values())
                    )
                    if sum(item["correctly_routed_rows"]["denominator"] for item in per_group.values())
                    else None
                ),
            },
            "by_true_group": per_group,
        },
        "group_mass": {
            name: group_probs[:, position].astype(float).tolist()
            for position, (name, _indices) in enumerate(MAIN_PARTITION)
        },
    }
    if router_probabilities is not None:
        router = np.asarray(router_probabilities, dtype=np.float64)
        if (
            router.ndim != 2
            or router.shape[0] != len(labels)
            or not np.isfinite(router).all()
            or (router < 0.0).any()
            or not np.allclose(router.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)
        ):
            raise ValueError("router probabilities must be normalized finite rows")
        if router_partition is None or router.shape[1] != len(router_partition):
            raise ValueError("router partition must match the router output width")
        part_targets = np.empty(N_CLASSES, dtype=np.int64)
        for part_index, (_name, indices) in enumerate(router_partition):
            for index in indices:
                part_targets[int(index)] = part_index
        routed_truth = part_targets[labels]
        result["router_accuracy"] = float(np.mean(np.argmax(router, axis=1) == routed_truth))
    return result


def make_h_oof_frame(
    ids: Sequence[Any],
    prompt_ids: Sequence[Any],
    fold: int,
    model: str,
    probabilities: Any,
) -> pd.DataFrame:
    """Build the canonical, locally stamped positional and named OOF schema."""
    canonical_model = str(model)
    id_values = [str(value) for value in ids]
    prompt_values = [str(value) for value in prompt_ids]
    if len(id_values) != len(prompt_values) or len(set(id_values)) != len(id_values):
        raise ValueError("OOF IDs and prompt IDs must align with unique IDs")
    probs = _validate_probability_matrix(probabilities, len(id_values), "probabilities")
    if int(fold) not in range(5):
        raise ValueError("OOF fold must be in the frozen 0..4 roster")
    frame = pd.DataFrame(
        {
            "id": id_values,
            "prompt_id": prompt_values,
            "fold": np.full(len(id_values), int(fold), dtype=np.int64),
            "model": np.full(len(id_values), canonical_model, dtype=object),
        }
    )
    for index in range(N_CLASSES):
        frame[f"p_{index:02d}"] = probs[:, index]
    for index, label in enumerate(contracts.CANONICAL_LABELS):
        frame[f"prob_{label}"] = probs[:, index]
    frame["scope_tag"] = SCOPE_TAG
    frame["submission_clearance"] = SUBMISSION_CLEARANCE
    return frame


def _json_safe(value: Any) -> bool:
    try:
        json.dumps(value, sort_keys=True, allow_nan=False)
        return True
    except (TypeError, ValueError):
        return False


__all__ = [
    "ARM_IDS",
    "FAMILY_PARTITION",
    "H04_PARTITION",
    "HArmFit",
    "INPUT_DIM",
    "MAIN_PARTITION",
    "PRIMARY_ALPHA",
    "SEEDS",
    "TRAIN_STEPS",
    "blend_conditionals",
    "compute_d2_weights",
    "fit_h_arm",
    "fit_predict_h02_split",
    "fit_predict_h_arm_split",
    "fit_predict_h_arms_split",
    "group_diagnostics",
    "make_h_oof_frame",
    "parameter_counts",
    "predict_h_arm",
]
