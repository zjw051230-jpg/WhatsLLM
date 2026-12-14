"""Exact R11 swap/SC losses and deterministic matched logical batching."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from whatsllm.experiments.r11.contracts import (
    EDGE_WEIGHTS,
    GROUP_INDICES,
    LABEL_TO_INDEX,
    N_LABELS,
    PAIR_EDGES,
    R11ContractError,
    d2_class_weights,
)

SWAP_TEMPERATURE = 1.0
SWAP_COEFFICIENT = 0.25
SC_TEMPERATURE = 0.12
P2_BATCH_MAX = 36


@dataclass(frozen=True)
class LogicalStep:
    """One optimizer update: prompt pair, rotating singleton, or P2 chunk."""

    row_indices: tuple[int, ...]
    kind: str
    prompt_ids: tuple[str, ...]
    aux_prompt_weights: tuple[float, ...] = ()

    @property
    def has_auxiliary(self) -> bool:
        return self.kind in {"official_pair", "p1_pair"}


@dataclass(frozen=True)
class EpochPlan:
    steps: tuple[LogicalStep, ...]
    row_weights: np.ndarray
    epoch: int
    stream_seed: int
    excluded_folds: tuple[int, ...]

    @property
    def n_steps(self) -> int:
        return len(self.steps)


@dataclass(frozen=True)
class SwapTasks:
    left_rows: np.ndarray
    right_rows: np.ndarray
    edge_indices: np.ndarray
    weights: np.ndarray


def edge_weight_sum() -> float:
    return float(np.sum(np.asarray(EDGE_WEIGHTS, dtype=np.float64)))


def class_incident_edge_mass(label_index: int) -> float:
    return float(
        sum(
            weight
            for (left, right), weight in zip(PAIR_EDGES, EDGE_WEIGHTS)
            if label_index in (left, right)
        )
    )


def swap_delta(scores_a: torch.Tensor, scores_b: torch.Tensor, i: int, j: int) -> torch.Tensor:
    """Return the correct-assignment advantage Δ = d_ij(a) - d_ij(b)."""
    if scores_a.shape[-1] != N_LABELS or scores_b.shape[-1] != N_LABELS:
        raise ValueError("Swap endpoints must use the canonical 18-class score axis")
    d_a = scores_a[..., i] - scores_a[..., j]
    d_b = scores_b[..., i] - scores_b[..., j]
    return d_a - d_b


def swap_loss(scores_a: torch.Tensor, scores_b: torch.Tensor, i: int, j: int, temperature: float = 1.0) -> torch.Tensor:
    if temperature <= 0.0:
        raise ValueError("Swap temperature must be positive")
    return F.softplus(-swap_delta(scores_a, scores_b, i, j) / temperature)


def weighted_swap_loss(
    logits: torch.Tensor,
    left_rows: Sequence[int] | np.ndarray | torch.Tensor,
    right_rows: Sequence[int] | np.ndarray | torch.Tensor,
    edge_indices: Sequence[int] | np.ndarray | torch.Tensor,
    weights: Sequence[float] | np.ndarray | torch.Tensor,
    *,
    temperature: float = SWAP_TEMPERATURE,
) -> torch.Tensor:
    """Compute a weighted sum of edge swaps from one shared forward matrix."""
    if logits.ndim != 2 or logits.shape[1] != N_LABELS:
        raise ValueError("Swap logits must have shape (rows, 18)")
    device = logits.device
    left = torch.as_tensor(left_rows, dtype=torch.long, device=device)
    right = torch.as_tensor(right_rows, dtype=torch.long, device=device)
    edge_ix = torch.as_tensor(edge_indices, dtype=torch.long, device=device)
    compute_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    weight = torch.as_tensor(weights, dtype=compute_dtype, device=device)
    if not (left.ndim == right.ndim == edge_ix.ndim == weight.ndim == 1):
        raise ValueError("Swap task arrays must be vectors")
    if not (len(left) == len(right) == len(edge_ix) == len(weight)):
        raise ValueError("Swap task arrays must align")
    if len(left) == 0:
        return logits.sum() * 0.0
    if not torch.isfinite(weight).all() or torch.any(weight < 0):
        raise ValueError("Swap weights must be finite and nonnegative")
    edges = torch.as_tensor(PAIR_EDGES, dtype=torch.long, device=device)[edge_ix]
    li, ri = edges[:, 0], edges[:, 1]
    a, b = logits[left].to(compute_dtype), logits[right].to(compute_dtype)
    delta = (a.gather(1, li[:, None]).squeeze(1) - a.gather(1, ri[:, None]).squeeze(1))
    delta -= b.gather(1, li[:, None]).squeeze(1) - b.gather(1, ri[:, None]).squeeze(1)
    return torch.sum(weight * F.softplus(-delta / float(temperature)))


def _label_index(value: Any) -> int:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        value = int(value)
        if 0 <= value < N_LABELS:
            return value
    try:
        return LABEL_TO_INDEX[str(value)]
    except KeyError as exc:
        raise R11ContractError("Batch label is outside the canonical roster") from exc


def _prompt_rows(frame: Any, prompt: str) -> dict[int, int]:
    rows = np.flatnonzero(frame["prompt_id"].astype(str).eq(prompt).to_numpy())
    roster: dict[int, int] = {}
    for row in rows:
        label = _label_index(frame.iloc[row]["label"])
        if label in roster:
            raise R11ContractError("A complete prompt has duplicate model labels")
        roster[label] = int(row)
    return roster


def _ordered_prompt_rows(frame: Any, prompt: str) -> tuple[int, ...]:
    roster = _prompt_rows(frame, prompt)
    if set(roster) != set(range(N_LABELS)):
        raise R11ContractError("Only complete 18-row prompts can enter swap batching")
    return tuple(roster[index] for index in range(N_LABELS))


def _stable_seed(seed: int, excluded_folds: Sequence[int], epoch: int) -> int:
    key = f"NTL-R11|{int(seed)}|{','.join(map(str, sorted(excluded_folds)))}|{int(epoch)}".encode()
    digest = __import__("hashlib").sha256(key).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def build_epoch_plan(
    frame: Any,
    *,
    seed: int,
    excluded_folds: Sequence[int],
    epoch: int,
    p2_batch_max: int = P2_BATCH_MAX,
) -> EpochPlan:
    """Pair complete official/P1 prompts; reserve singleton and P2 for CE.

    The stream is keyed by seed, sorted exclusions and epoch, never arm. Thus
    matched M/X runs share step ordering, sample order, padding and dropout RNG.
    """
    if p2_batch_max != 36:
        raise R11ContractError("R11 freezes P2 chunk size at 36 rows")
    required = {"id", "prompt_id", "label", "source_group"}
    if not required.issubset(frame.columns):
        raise R11ContractError("Batch frame lacks IDs, prompt, labels or source")
    excluded = tuple(sorted(int(fold) for fold in excluded_folds))
    if len(excluded) not in (1, 2) or not set(excluded).issubset(range(5)):
        raise R11ContractError("Epoch plan requires one or two excluded folds")
    official_prompts = sorted(
        set(frame.loc[frame["source_group"].astype(str).eq("official"), "prompt_id"].astype(str))
    )
    p1_prompts = sorted(
        set(frame.loc[frame["source_group"].astype(str).eq("p1"), "prompt_id"].astype(str))
    )
    p2_rows = np.flatnonzero(frame["source_group"].astype(str).eq("p2").to_numpy())
    expected_official = 40 if len(excluded) == 1 else 30
    if len(official_prompts) != expected_official or len(p1_prompts) != 137 or len(p2_rows) != 767:
        raise R11ContractError("D2 batch sources have invalid prompt or row counts")
    for prompt in official_prompts + p1_prompts:
        _ordered_prompt_rows(frame, prompt)
    rng = np.random.Generator(np.random.PCG64(_stable_seed(seed, excluded, epoch)))
    off_order = [official_prompts[i] for i in rng.permutation(len(official_prompts))]
    official_pair_count = len(off_order) // 2
    if len(off_order) % 2:
        raise R11ContractError("Official complete prompts must pair without a singleton")

    # The P1 singleton is deterministic and rotates across epochs; paired P1
    # order is then independently shuffled with the same arm-neutral stream.
    singleton = p1_prompts[int(epoch) % len(p1_prompts)]
    p1_rest = [prompt for prompt in p1_prompts if prompt != singleton]
    p1_order = [p1_rest[i] for i in rng.permutation(len(p1_rest))]
    official_prompt_weight = (2.0 / 3.0) / len(off_order)
    p1_prompt_weight = (1.0 / 3.0) / len(p1_order)
    steps: list[LogicalStep] = []

    def add_pairs(order: Sequence[str], source: str, prompt_weight: float) -> None:
        for pos in range(0, len(order), 2):
            t, u = order[pos], order[pos + 1]
            rows = _ordered_prompt_rows(frame, t) + _ordered_prompt_rows(frame, u)
            steps.append(
                LogicalStep(
                    rows,
                    "official_pair" if source == "official" else "p1_pair",
                    (t, u),
                    (prompt_weight, prompt_weight),
                )
            )

    add_pairs(off_order, "official", official_prompt_weight)
    add_pairs(p1_order, "p1", p1_prompt_weight)
    steps.append(
        LogicalStep(_ordered_prompt_rows(frame, singleton), "p1_singleton", (singleton,))
    )
    p2_shuffled = p2_rows[rng.permutation(len(p2_rows))]
    for start in range(0, len(p2_shuffled), p2_batch_max):
        chunk = tuple(int(row) for row in p2_shuffled[start : start + p2_batch_max])
        steps.append(LogicalStep(chunk, "p2_ce", ()))
    step_order = rng.permutation(len(steps))
    shuffled_steps = tuple(steps[int(index)] for index in step_order)
    expected_steps = 111 if len(excluded) == 1 else 106
    if len(shuffled_steps) != expected_steps:
        raise R11ContractError("Logical step count differs from the frozen R11 schedule")
    aux_mass = sum(sum(step.aux_prompt_weights) for step in shuffled_steps)
    if not np.isclose(aux_mass, 1.0, atol=1e-12, rtol=0.0):
        raise R11ContractError("Auxiliary prompt weights must sum to exactly one")
    labels = frame["label"].tolist()
    sources = frame["source_group"].astype(str).tolist()
    weights = d2_class_weights(labels, sources)
    row_visits = np.zeros(len(frame), dtype=np.int64)
    for step in shuffled_steps:
        row_visits[np.asarray(step.row_indices, dtype=np.int64)] += 1
    if not np.all(row_visits == 1):
        raise R11ContractError("Each D2 row must occur exactly once per epoch")
    return EpochPlan(shuffled_steps, weights, int(epoch), _stable_seed(seed, excluded, epoch), excluded)


def make_swap_tasks(frame: Any, step: LogicalStep, arm: str) -> SwapTasks:
    """Build local row indices for matched or partner-swapped edge terms."""
    if not step.has_auxiliary:
        empty = np.zeros(0, dtype=np.int64)
        return SwapTasks(empty, empty, empty, np.zeros(0, dtype=np.float64))
    if arm not in {"M", "FM", "X"}:
        raise ValueError("Swap tasks are defined only for M/FM/X")
    local = {int(global_row): pos for pos, global_row in enumerate(step.row_indices)}
    by_prompt = {prompt: _prompt_rows(frame, prompt) for prompt in step.prompt_ids}
    if len(step.prompt_ids) != 2 or any(set(rows) != set(range(N_LABELS)) for rows in by_prompt.values()):
        raise R11ContractError("Pair task requires two complete endpoint prompts")
    t, u = step.prompt_ids
    prompt_weights = dict(zip(step.prompt_ids, step.aux_prompt_weights))
    left_rows: list[int] = []
    right_rows: list[int] = []
    edge_indices: list[int] = []
    weights: list[float] = []
    for edge_index, (i, j) in enumerate(PAIR_EDGES):
        for anchor_prompt, partner_prompt in ((t, u), (u, t)):
            if arm == "X":
                left_global = by_prompt[anchor_prompt][i]
                right_global = by_prompt[partner_prompt][j]
            else:
                left_global = by_prompt[anchor_prompt][i]
                right_global = by_prompt[anchor_prompt][j]
            if left_global not in local or right_global not in local:
                raise R11ContractError("Swap endpoints are absent from the logical step")
            left_rows.append(local[left_global])
            right_rows.append(local[right_global])
            edge_indices.append(edge_index)
            weights.append(prompt_weights[anchor_prompt] * EDGE_WEIGHTS[edge_index])
    if arm == "X":
        task_keys = list(zip(left_rows, right_rows))
        if any(left == right for left, right in task_keys):
            raise R11ContractError("Cross-prompt X cannot self-pair a row")
    return SwapTasks(
        np.asarray(left_rows, dtype=np.int64),
        np.asarray(right_rows, dtype=np.int64),
        np.asarray(edge_indices, dtype=np.int64),
        np.asarray(weights, dtype=np.float64),
    )


def _group_edge_positions() -> dict[str, np.ndarray]:
    return {
        name: np.asarray(
            [position for position, edge in enumerate(PAIR_EDGES) if edge[0] in members],
            dtype=np.int64,
        )
        for name, members in GROUP_INDICES.items()
    }


GROUP_EDGE_POSITIONS = _group_edge_positions()


def group_microbatch_positions(labels: Sequence[Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.asarray([_label_index(value) for value in labels], dtype=np.int64)
    return tuple(np.flatnonzero(np.isin(indices, GROUP_INDICES[group])) for group in GROUP_INDICES)  # type: ignore[return-value]


def step_group_losses(
    logits: torch.Tensor,
    labels: Sequence[Any],
    row_weights: Sequence[float] | np.ndarray,
    *,
    frame: Any,
    step: LogicalStep,
    arm: str,
    n_steps: int,
    auxiliary: str = "swap",
    features: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Return the three additive group contributions for exact microbatching."""
    if logits.shape != (len(step.row_indices), N_LABELS):
        raise ValueError("Step logits must align with the step's 18-score rows")
    if n_steps <= 0:
        raise ValueError("Epoch must contain at least one step")
    y = torch.as_tensor([_label_index(value) for value in labels], dtype=torch.long, device=logits.device)
    w_full = np.asarray(row_weights, dtype=np.float64)
    if len(w_full) != len(frame):
        raise ValueError("D2 row weights must align with the full fit frame")
    local_global = np.asarray(step.row_indices, dtype=np.int64)
    local_w = torch.as_tensor(w_full[local_global], dtype=torch.float32, device=logits.device)
    ce_rows = F.cross_entropy(logits.float(), y, reduction="none")
    contributions: list[torch.Tensor] = []
    task = make_swap_tasks(frame, step, arm) if step.has_auxiliary and arm in {"M", "FM", "X"} and auxiliary == "swap" else None
    for group_name, positions in zip(GROUP_INDICES, group_microbatch_positions(labels)):
        value = torch.sum(local_w[positions] * ce_rows[positions])
        if task is not None:
            keep = np.isin(task.edge_indices, GROUP_EDGE_POSITIONS[group_name])
            if keep.any():
                value = value + SWAP_COEFFICIENT * weighted_swap_loss(
                    logits,
                    task.left_rows[keep],
                    task.right_rows[keep],
                    task.edge_indices[keep],
                    task.weights[keep],
                )
        elif step.has_auxiliary and auxiliary == "sc":
            if features is None:
                raise ValueError("SC requires pre-dropout pooled feature vectors")
            sc = _step_sc_group_loss(features, y, step, positions, group_name, frame, logits.device)
            aux_weight = dict(zip(step.prompt_ids, step.aux_prompt_weights))
            value = value + SWAP_COEFFICIENT * sc * sum(aux_weight.values())
        contributions.append(value * float(n_steps))
    return tuple(contributions)


def step_objective(*args: Any, **kwargs: Any) -> torch.Tensor:
    return torch.stack(step_group_losses(*args, **kwargs)).sum()


def _step_sc_group_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    step: LogicalStep,
    group_positions: np.ndarray,
    group_name: str,
    frame: Any,
    device: torch.device,
) -> torch.Tensor:
    if not step.has_auxiliary or len(step.prompt_ids) != 2:
        return features.sum() * 0.0
    local_pos = np.asarray(group_positions, dtype=np.int64)
    subset = features[torch.as_tensor(local_pos, dtype=torch.long, device=device)].float()
    label_subset = labels[torch.as_tensor(local_pos, dtype=torch.long, device=device)]
    local_global = [step.row_indices[int(pos)] for pos in local_pos]
    # Resolve prompt membership from the actual row metadata; this also works
    # when a caller's frame has a non-default pandas index.
    prompt_subset = [
        str(frame.iloc[step.row_indices[int(pos)]]["prompt_id"])
        for pos in local_pos
    ]
    group_mean = supervised_contrastive_loss(subset, label_subset, prompt_subset, temperature=SC_TEMPERATURE)
    return group_mean * (len(GROUP_INDICES[group_name]) / 18.0)


def step_microbatch_objective(
    logits: torch.Tensor,
    labels: Sequence[Any],
    row_weights: Sequence[float] | np.ndarray,
    *,
    frame: Any,
    step: LogicalStep,
    arm: str,
    n_steps: int,
    group_name: str,
    group_positions: Sequence[int] | np.ndarray,
    auxiliary: str = "swap",
    features: torch.Tensor | None = None,
) -> torch.Tensor:
    """One 14/8/14 group block contribution, with matched edges kept local."""
    if group_name not in GROUP_INDICES or n_steps <= 0:
        raise ValueError("Unknown R11 confusion group or empty epoch")
    selected = np.asarray(group_positions, dtype=np.int64)
    if len(selected) == 0:
        if logits.shape != (0, N_LABELS) or len(labels) != 0:
            raise ValueError("Empty group contribution must have empty 18-class logits and labels")
        return logits.sum() * 0.0
    if logits.shape != (len(selected), N_LABELS) or len(labels) != len(selected):
        raise ValueError("Microbatch logits and labels must align to one full group block")
    y = torch.as_tensor([_label_index(value) for value in labels], dtype=torch.long, device=logits.device)
    fit_weights = np.asarray(row_weights, dtype=np.float64)
    full_rows = np.asarray(step.row_indices, dtype=np.int64)
    selected_global = full_rows[selected]
    local_weights = torch.as_tensor(fit_weights[selected_global], dtype=torch.float32, device=logits.device)
    loss = torch.sum(local_weights * F.cross_entropy(logits.float(), y, reduction="none"))
    if step.has_auxiliary and auxiliary == "swap" and arm in {"M", "FM", "X"}:
        task = make_swap_tasks(frame, step, arm)
        edge_keep = np.isin(task.edge_indices, GROUP_EDGE_POSITIONS[group_name])
        if edge_keep.any():
            local_map = {int(old): new for new, old in enumerate(selected.tolist())}
            left_old = task.left_rows[edge_keep]
            right_old = task.right_rows[edge_keep]
            if any(int(value) not in local_map for value in left_old) or any(int(value) not in local_map for value in right_old):
                raise R11ContractError("A within-group swap edge escaped its 14/8/14 microbatch")
            left = np.asarray([local_map[int(value)] for value in left_old], dtype=np.int64)
            right = np.asarray([local_map[int(value)] for value in right_old], dtype=np.int64)
            loss = loss + SWAP_COEFFICIENT * weighted_swap_loss(
                logits, left, right, task.edge_indices[edge_keep], task.weights[edge_keep]
            )
    elif step.has_auxiliary and auxiliary == "sc":
        if features is None or features.shape[0] != len(selected):
            raise ValueError("SC group microbatch requires aligned pre-dropout features")
        prompt_values = [str(frame.iloc[int(row)]["prompt_id"]) for row in selected_global]
        group_mean = supervised_contrastive_loss(features, y, prompt_values, temperature=SC_TEMPERATURE)
        prompt_weight_sum = sum(step.aux_prompt_weights)
        loss = loss + SWAP_COEFFICIENT * group_mean * (len(GROUP_INDICES[group_name]) / 18.0) * prompt_weight_sum
    return loss * float(n_steps)


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: Sequence[Any] | torch.Tensor,
    prompt_ids: Sequence[Any],
    *,
    temperature: float = SC_TEMPERATURE,
) -> torch.Tensor:
    """Paired-prompt same-model positive, with all other group rows negative."""
    if temperature <= 0.0 or features.ndim != 2 or len(features) != len(prompt_ids):
        raise ValueError("SC features, prompt IDs or temperature are invalid")
    y = labels if torch.is_tensor(labels) else torch.as_tensor([_label_index(v) for v in labels], device=features.device)
    y = y.to(device=features.device, dtype=torch.long)
    prompts = np.asarray([str(value) for value in prompt_ids], dtype=object)
    if len(y) != len(features) or len(set(prompts.tolist())) != 2:
        raise ValueError("SC requires exactly two aligned prompts")
    prompt_counts = [int(np.sum(prompts == prompt)) for prompt in set(prompts.tolist())]
    if len(features) % 2 or prompt_counts[0] != prompt_counts[1]:
        raise ValueError("SC requires a balanced 2m-row paired-prompt group")
    for prompt in set(prompts.tolist()):
        local_labels = np.asarray(y.detach().cpu())[prompts == prompt]
        if len(local_labels) != len(set(local_labels.tolist())):
            raise ValueError("SC prompt group has duplicate model labels")
    norms = F.normalize(features.float(), p=2.0, dim=1, eps=1e-12)
    similarities = norms @ norms.T / float(temperature)
    losses: list[torch.Tensor] = []
    for row in range(len(features)):
        same_label_other_prompt = np.flatnonzero(
            (np.asarray(y.detach().cpu()) == int(y[row].item()))
            & (prompts != prompts[row])
        )
        if len(same_label_other_prompt) != 1:
            raise ValueError("Each SC anchor must have one same-label other-prompt positive")
        candidates = [col for col in range(len(features)) if col != row]
        if len(candidates) != 2 * (
            len(features) // 2 - 1
        ) + 1:
            raise ValueError("SC group does not have exactly 2m rows")
        positive = int(same_label_other_prompt[0])
        losses.append(-similarities[row, positive] + torch.logsumexp(similarities[row, candidates], dim=0))
    return torch.stack(losses).mean()


def scale_step_contribution(step_loss: torch.Tensor, n_steps: int) -> torch.Tensor:
    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    return step_loss * float(n_steps)

