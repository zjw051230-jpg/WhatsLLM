"""Shared-trunk, final-block rank-4 value adapters for R06A M7C-1."""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from torch import nn
from torch.nn import functional as F

from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY


def family_contrast_basis(n_conditions: int, *, dtype: Any = np.float64) -> np.ndarray:
    """Orthonormal Helmert basis for the zero-sum family contrast subspace."""
    if n_conditions < 1:
        raise ValueError("each family must have at least one condition")
    basis = np.zeros((n_conditions, n_conditions - 1), dtype=dtype)
    for column in range(n_conditions - 1):
        scale = math.sqrt((column + 1) * (column + 2))
        basis[: column + 1, column] = 1.0 / scale
        basis[column + 1, column] = -(column + 1) / scale
    return basis


class SharedTrunkValueAdapter(nn.Module):
    """Rank-r family mean plus orthonormal per-condition contrasts.

    For condition ``k`` in family ``f``, ``DeltaB_k`` is synthesized as a row
    of a Helmert basis times free contrast coordinates. Consequently the sum
    of the condition contrasts in each family is identically zero, without a
    projection step after optimizer updates.
    """

    def __init__(
        self,
        conditions: Sequence[str] = CANONICAL_LABELS,
        families: Sequence[str] | None = None,
        *,
        in_features: int,
        out_features: int,
        rank: int = 4,
        alpha: float = 4.0,
    ) -> None:
        super().__init__()
        self.conditions = tuple(map(str, conditions))
        if not self.conditions or len(set(self.conditions)) != len(self.conditions):
            raise ValueError("conditions must be non-empty and unique")
        if families is None:
            family_map = LABEL_TO_FAMILY
            try:
                families = [family_map[label] for label in self.conditions]
            except KeyError as exc:
                raise ValueError(f"no family mapping for condition {exc.args[0]}") from exc
        self.families_by_condition = tuple(map(str, families))
        if len(self.families_by_condition) != len(self.conditions):
            raise ValueError("families must align with conditions")
        if in_features < 1 or out_features < 1 or rank < 1 or alpha <= 0:
            raise ValueError("adapter dimensions and alpha must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / self.rank

        family_names = tuple(dict.fromkeys(self.families_by_condition))
        self.family_names = family_names
        family_index = {name: index for index, name in enumerate(family_names)}
        self.condition_family_indices = tuple(family_index[name] for name in self.families_by_condition)
        self._family_condition_rows: list[tuple[int, ...]] = []
        self.family_means = nn.Parameter(torch.zeros(len(family_names), out_features, rank, dtype=torch.float32))
        self.contrast_parameters = nn.ParameterList()
        self._contrast_keys: list[int | None] = []
        self._condition_contrast_rows: list[int] = []
        for family_index_value, family_name in enumerate(family_names):
            rows = tuple(i for i, family in enumerate(self.families_by_condition) if family == family_name)
            self._family_condition_rows.append(rows)
            basis = family_contrast_basis(len(rows))
            self.register_buffer(f"contrast_basis_{family_index_value}", torch.as_tensor(basis, dtype=torch.float32))
            if len(rows) > 1:
                parameter = nn.Parameter(torch.zeros(len(rows) - 1, out_features, rank, dtype=torch.float32))
                self.contrast_parameters.append(parameter)
                self._contrast_keys.append(len(self.contrast_parameters) - 1)
            else:
                self._contrast_keys.append(None)
        for condition_index, family_index_value in enumerate(self.condition_family_indices):
            rows = self._family_condition_rows[family_index_value]
            self._condition_contrast_rows.append(rows.index(condition_index))

        self.A = nn.Parameter(torch.empty(rank, in_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def family_contrast(self, condition_index: int) -> torch.Tensor:
        if not 0 <= int(condition_index) < len(self.conditions):
            raise IndexError("condition index is outside the registered list")
        family_index = self.condition_family_indices[int(condition_index)]
        parameter_index = self._contrast_keys[family_index]
        if parameter_index is None:
            return self.family_means.new_zeros((self.out_features, self.rank))
        row = self._condition_contrast_rows[int(condition_index)]
        basis = getattr(self, f"contrast_basis_{family_index}")
        return torch.einsum("j,jdr->dr", basis[row], self.contrast_parameters[parameter_index])

    def effective_B(self, condition_index: int, *, mode: str = "full") -> torch.Tensor:
        if mode not in {"full", "C0"}:
            raise ValueError("mode must be 'full' or 'C0'")
        family_index = self.condition_family_indices[int(condition_index)]
        base = self.family_means[family_index]
        return base if mode == "C0" else base + self.family_contrast(int(condition_index))

    def delta_for_batch(
        self,
        hidden: torch.Tensor,
        condition_indices: Sequence[int] | torch.Tensor | int,
        *,
        mode: str = "full",
    ) -> torch.Tensor:
        """Return ``(alpha/r) * (B_f + DeltaB_k) @ A @ hidden``."""
        if hidden.ndim != 3 or hidden.shape[-1] != self.in_features:
            raise ValueError("hidden must have shape batch x sequence x in_features")
        if isinstance(condition_indices, int):
            condition_tensor = torch.full(
                (hidden.shape[0],), int(condition_indices), dtype=torch.long, device=hidden.device
            )
        else:
            condition_tensor = torch.as_tensor(condition_indices, dtype=torch.long, device=hidden.device)
        if condition_tensor.shape != (hidden.shape[0],):
            raise ValueError("condition_indices must contain one condition per batch row")
        if torch.any(condition_tensor < 0) or torch.any(condition_tensor >= len(self.conditions)):
            raise ValueError("condition index is outside the registered list")

        hidden32 = hidden.to(dtype=torch.float32)
        latent = F.linear(hidden32, self.A)
        effective = torch.stack(
            [self.effective_B(int(index), mode=mode) for index in condition_tensor.detach().cpu().tolist()],
            dim=0,
        )
        delta = torch.einsum("btr,bdr->btd", latent, effective)
        return (delta * self.scale).to(dtype=hidden.dtype)

    def forward(self, hidden: torch.Tensor, condition_indices: Sequence[int] | torch.Tensor | int, *, mode: str = "full") -> torch.Tensor:
        return self.delta_for_batch(hidden, condition_indices, mode=mode)

    def shrinkage_loss(self) -> torch.Tensor:
        """Registered L2 shrinkage terms (coefficients applied by the trainer)."""
        mean_penalty = self.family_means.square().mean()
        condition_deltas = torch.stack([self.family_contrast(i) for i in range(len(self.conditions))])
        contrast_penalty = condition_deltas.square().mean()
        return mean_penalty, contrast_penalty

    def family_sum_max_abs(self) -> float:
        maximum = 0.0
        for rows in self._family_condition_rows:
            if len(rows) <= 1:
                continue
            total = torch.stack([self.family_contrast(row) for row in rows]).sum(dim=0)
            maximum = max(maximum, float(total.detach().abs().max().cpu()))
        return maximum

    def trainable_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)


def serial_shared_condition_outputs(
    trunk: Callable[[Any], Any],
    final: Callable[[Any, str], Any],
    inputs: Any,
    conditions: Sequence[str],
) -> tuple[list[Any], list[Any]]:
    """Evaluate conditions with recomputed or cached shared-trunk states."""
    if not conditions:
        raise ValueError("conditions must be non-empty")
    serial = [final(trunk(inputs), condition) for condition in conditions]
    shared_hidden = trunk(inputs)
    shared = [final(shared_hidden, condition) for condition in conditions]
    return serial, shared


def verify_serial_shared_parity(
    trunk: Callable[[Any], Any],
    final: Callable[[Any, str], Any],
    inputs: Any,
    conditions: Sequence[str],
    *,
    tolerance: float = 1e-4,
) -> dict[str, float | bool]:
    serial, shared = serial_shared_condition_outputs(trunk, final, inputs, conditions)
    maximum = 0.0
    for left, right in zip(serial, shared):
        difference = (torch.as_tensor(left, dtype=torch.float32) - torch.as_tensor(right, dtype=torch.float32)).abs()
        if difference.numel():
            maximum = max(maximum, float(difference.max().detach().cpu()))
    return {"max_abs_diff": maximum, "tolerance": float(tolerance), "passed": bool(maximum < tolerance)}


def fit_inner_oof_a1_tb(
    scores: Any,
    labels: Sequence[str],
    prompt_ids: Sequence[str],
    *,
    outer_validation_prompt_ids: Sequence[str],
    l2_reg: float = 0.05,
) -> dict[str, Any]:
    """Fit A1-TB on clean training-side inner holdout scores only.

    ``scores`` must be one row per inner OOF prompt-level example.  The explicit
    outer prompt set is checked here so callers cannot accidentally calibrate
    on the outer validation fold.
    """
    x = np.asarray(scores, dtype=np.float64)
    y_labels = tuple(map(str, labels))
    prompts = tuple(map(str, prompt_ids))
    outer_prompts = set(map(str, outer_validation_prompt_ids))
    if x.ndim != 2 or x.shape != (len(y_labels), len(CANONICAL_LABELS)) or len(prompts) != len(y_labels):
        raise ValueError("scores, labels, and prompt_ids do not align")
    if not np.isfinite(x).all():
        raise ValueError("inner OOF scores must be finite")
    if outer_prompts.intersection(prompts):
        raise ValueError("outer validation prompts cannot enter A1-TB calibration")
    if set(y_labels).difference(CANONICAL_LABELS):
        raise ValueError("calibration labels must be canonical")
    if set(y_labels) != set(CANONICAL_LABELS):
        raise ValueError("inner calibration data must contain every canonical label")
    y = np.asarray([CANONICAL_LABELS.index(label) for label in y_labels], dtype=np.int64)
    class_count = np.bincount(y, minlength=len(CANONICAL_LABELS))
    sample_weights = 1.0 / class_count[y]
    sample_weights *= len(y) / sample_weights.sum()
    helmert = family_contrast_basis(len(CANONICAL_LABELS), dtype=np.float64)

    def unpack(vector: np.ndarray) -> tuple[float, np.ndarray]:
        return float(np.exp(vector[0])), helmert @ vector[1:]

    def objective(vector: np.ndarray) -> float:
        temperature, bias = unpack(vector)
        z = x / temperature + bias
        nll = np.sum(sample_weights * (logsumexp(z, axis=1) - z[np.arange(len(y)), y])) / sample_weights.sum()
        return float(nll + 0.5 * l2_reg * float(bias @ bias))

    def constraints(vector: np.ndarray) -> np.ndarray:
        bias = helmert @ vector[1:]
        return np.r_[5.0 - bias, 5.0 + bias]

    result = minimize(
        objective,
        np.zeros(len(CANONICAL_LABELS), dtype=np.float64),
        method="SLSQP",
        bounds=[(math.log(0.005), math.log(50.0))] + [(None, None)] * (len(CANONICAL_LABELS) - 1),
        constraints=[{"type": "ineq", "fun": constraints}],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"A1-TB fit failed: {result.message}")
    temperature, bias = unpack(result.x)
    from .m7c0_atlas_ngram import _exact_zero_sum_bias

    bias = _exact_zero_sum_bias(bias)
    bias_map = {label: float(bias[index]) for index, label in enumerate(CANONICAL_LABELS)}
    return {
        "format": "r06a_a1_tb_v1",
        "temperature": float(temperature),
        "bias": bias_map,
        "fit_objective": float(result.fun),
        "l2_reg": float(l2_reg),
        "penalty_coefficient": float(0.5 * l2_reg),
        "inner_oof_rows": int(len(y)),
        "inner_oof_prompts": int(len(set(prompts))),
        "label_order": list(CANONICAL_LABELS),
    }


def calibrate_a1_tb(scores: Any, state: dict[str, Any]) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(CANONICAL_LABELS) or not np.isfinite(x).all():
        raise ValueError("scores must be a finite n x 18 matrix")
    if state.get("format") != "r06a_a1_tb_v1" or state.get("label_order") != list(CANONICAL_LABELS):
        raise ValueError("A1-TB state format or label order is invalid")
    bias_map = state.get("bias")
    if not isinstance(bias_map, dict) or set(bias_map) != set(CANONICAL_LABELS):
        raise ValueError("A1-TB bias must cover every canonical label")
    bias = np.asarray([float(bias_map[label]) for label in CANONICAL_LABELS], dtype=np.float64)
    if not np.isfinite(bias).all() or np.max(np.abs(bias)) > 5.0:
        raise ValueError("A1-TB bias is outside its registered bounds")
    if abs(float(np.sum(bias, dtype=np.float64))) > 1e-12:
        raise ValueError("A1-TB bias must sum to zero")
    temperature = float(state["temperature"])
    if not np.isfinite(temperature) or not 0.005 <= temperature <= 50.0:
        raise ValueError("A1-TB temperature is outside its registered bounds")
    return softmax(x / temperature + bias, axis=1)


class Qwen3SharedTrunkExecutor:
    """Run Qwen3 blocks 0..26 once and condition the final block's v_proj.

    The executor captures the final decoder layer's normal forward arguments
    while making that one layer a pass-through. It then calls the original
    final layer with cached trunk states and a temporary ``v_proj`` hook.
    This uses the model's own causal mask and rotary embeddings, avoiding a
    second hand-written implementation of Qwen attention.
    """

    def __init__(self, model: Any, adapter: SharedTrunkValueAdapter) -> None:
        self.model = model
        self.core = model.model
        self.layers = self.core.layers
        if len(self.layers) != 28:
            raise ValueError(f"expected Qwen3-1.7B-Base to have 28 blocks, found {len(self.layers)}")
        self.final_layer = self.layers[-1]
        self.value_projection = self.final_layer.self_attn.v_proj
        if self.value_projection.in_features != adapter.in_features or self.value_projection.out_features != adapter.out_features:
            raise ValueError("adapter dimensions do not match the final block v_proj")
        if adapter.conditions != tuple(CANONICAL_LABELS):
            raise ValueError("adapter conditions must match canonical label order")
        self.adapter = adapter
        self.original_final_forward = self.final_layer.forward

    def _shared_hidden_and_kwargs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        captured: dict[str, Any] = {}

        def skip_last_block(hidden_states: torch.Tensor, *args: Any, **kwargs: Any):
            captured["hidden"] = hidden_states
            captured["args"] = args
            captured["kwargs"] = kwargs
            return (hidden_states,)

        self.final_layer.forward = skip_last_block
        try:
            self.core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        finally:
            self.final_layer.forward = self.original_final_forward
        if "hidden" not in captured:
            raise RuntimeError("Qwen3 final-block input was not captured")
        return captured["hidden"], captured["args"], captured["kwargs"]

    def _run_final(
        self,
        hidden: torch.Tensor,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        conditions: Sequence[int] | torch.Tensor | int,
        *,
        mode: str,
    ) -> torch.Tensor:
        def add_value_adapter(_module: nn.Module, module_args: tuple[Any, ...], output: torch.Tensor):
            contribution = self.adapter.delta_for_batch(module_args[0], conditions, mode=mode)
            return output + contribution.to(dtype=output.dtype)

        hook = self.value_projection.register_forward_hook(add_value_adapter)
        try:
            output = self.original_final_forward(hidden, *args, **kwargs)
        finally:
            hook.remove()
        final_hidden = output[0] if isinstance(output, (tuple, list)) else output
        return self.core.norm(final_hidden)

    def forward_selected(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        condition_indices: Sequence[int] | torch.Tensor,
        *,
        mode: str = "full",
    ) -> torch.Tensor:
        """Return final-normalized hidden states for one condition per row."""
        hidden, args, kwargs = self._shared_hidden_and_kwargs(input_ids, attention_mask)
        return self._run_final(hidden, args, kwargs, condition_indices, mode=mode)

    def iter_condition_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        mode: str = "full",
        condition_indices: Sequence[int] | None = None,
    ):
        """Yield final-normalized states while reusing the blocks 0..26 trunk."""
        hidden, args, kwargs = self._shared_hidden_and_kwargs(input_ids, attention_mask)
        indices = range(len(self.adapter.conditions)) if condition_indices is None else condition_indices
        for condition_index in indices:
            yield int(condition_index), self._run_final(
                hidden,
                args,
                kwargs,
                int(condition_index),
                mode=mode,
            )

    def serial_full_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        condition_index: int,
        *,
        mode: str = "full",
    ) -> torch.Tensor:
        """Reference path that runs the full model once for one condition."""
        def add_value_adapter(_module: nn.Module, module_args: tuple[Any, ...], output: torch.Tensor):
            contribution = self.adapter.delta_for_batch(module_args[0], int(condition_index), mode=mode)
            return output + contribution.to(dtype=output.dtype)

        hook = self.value_projection.register_forward_hook(add_value_adapter)
        try:
            result = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
            )
        finally:
            hook.remove()
        return result.logits

    def project_logits(self, normalized_hidden: torch.Tensor, position_start: int, position_end: int) -> torch.Tensor:
        """Project a small position slice; logits stay on-device for FP32 reduction.

        Callers should reduce each position chunk on the model device and only
        transfer the resulting per-passage or per-token vectors to the host.
        """
        return self.model.lm_head(normalized_hidden[:, position_start:position_end, :])


