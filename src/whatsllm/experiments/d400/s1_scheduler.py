"""Deterministic S1 queues, exact tier selection, and CPU-only preflight checks."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as torch_f

from .s1_registry import canonical_json_bytes


N_CLASSES = 18
N_PROMPTS = 50
N_ROWS = 900
N_FOLDS = 5
N_SEEDS = 2
EPOCHS = 3
FIXED_PER_CLASS = 40
REPLACEMENT_PER_CLASS = 400
POSITIONS_PER_EPOCH = 7920
POSITIONS_PER_FIT = 23760
MICRO_BATCH = 4
ACCUMULATION = 9
EFFECTIVE_BATCH = MICRO_BATCH * ACCUMULATION
UPDATES_PER_EPOCH = POSITIONS_PER_EPOCH // EFFECTIVE_BATCH
UPDATES_PER_FIT = EPOCHS * UPDATES_PER_EPOCH
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_DRAWS = 10000
BOOTSTRAP_SHA256 = "6c6e6736e16b5568c896665fbb4fcb8e690e6172462069c66ed44745339dfb15"
DEFAULT_TIERS = (50, 100, 200, 400)
PROMPT_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


class ScheduleError(ValueError):
    """Raised when a deterministic schedule cannot satisfy the locked contract."""


class TierSolverError(RuntimeError):
    """Raised when exact tier feasibility or optimality could not be established."""


def canonical_hash(parts: Sequence[Any]) -> str:
    return hashlib.sha256(canonical_json_bytes(list(parts))).hexdigest()


@dataclass(frozen=True)
class ScheduledPosition:
    epoch: int
    block: str
    class_index: int
    slot: int
    row_index: Any
    update_index: int
    microbatch_index: int
    position_hash: str

    @property
    def weight(self) -> Fraction:
        return position_weight(self.block)

    @property
    def update_multiplier(self) -> Fraction:
        return UPDATES_PER_EPOCH * self.weight


def position_weight(block: str) -> Fraction:
    if block == "F":
        return Fraction(2, 3 * N_CLASSES * FIXED_PER_CLASS)
    if block == "R":
        return Fraction(1, 3 * N_CLASSES * REPLACEMENT_PER_CLASS)
    raise ScheduleError(f"unknown position block: {block}")


def mass_contract() -> dict[str, Any]:
    w_fixed = position_weight("F")
    w_replace = position_weight("R")
    fixed_mass = FIXED_PER_CLASS * w_fixed
    replacement_mass = REPLACEMENT_PER_CLASS * w_replace
    total_per_class = fixed_mass + replacement_mass
    if (w_fixed, w_replace, fixed_mass, replacement_mass, total_per_class) != (
        Fraction(1, 1080),
        Fraction(1, 21600),
        Fraction(1, 27),
        Fraction(1, 54),
        Fraction(1, 18),
    ):
        raise AssertionError("S1 mass constants no longer match the locked registry")
    return {
        "fixed_weight": str(w_fixed),
        "replacement_weight": str(w_replace),
        "single_position_ratio": "20:1",
        "fixed_mass_per_class": str(fixed_mass),
        "replacement_mass_per_class": str(replacement_mass),
        "total_mass_per_class": str(total_per_class),
        "total_mass_all_classes": str(N_CLASSES * total_per_class),
        "positions_per_class_per_epoch": FIXED_PER_CLASS + REPLACEMENT_PER_CLASS,
        "positions_per_epoch": POSITIONS_PER_EPOCH,
        "positions_per_fit": POSITIONS_PER_FIT,
        "updates_per_epoch": UPDATES_PER_EPOCH,
        "updates_per_fit": UPDATES_PER_FIT,
        "effective_batch": EFFECTIVE_BATCH,
        "micro_batch": MICRO_BATCH,
        "accumulation": ACCUMULATION,
        "update_weight_multiplier": f"{UPDATES_PER_EPOCH} * w_i",
        "renormalization": "none; sum weighted per-position losses across microbatches",
    }


def _validate_row_pools(
    official_rows_by_class: Mapping[int, Sequence[Any]],
    replacement_rows_by_class: Mapping[int, Sequence[Any]],
) -> None:
    expected = set(range(N_CLASSES))
    if set(official_rows_by_class) != expected or set(replacement_rows_by_class) != expected:
        raise ScheduleError("row pools must contain exactly the 18 canonical class indices")
    for class_index in range(N_CLASSES):
        official = list(official_rows_by_class[class_index])
        replacement = list(replacement_rows_by_class[class_index])
        if len(official) != FIXED_PER_CLASS:
            raise ScheduleError("each fixed pool must contain exactly 40 eligible rows")
        if len(replacement) not in (40, 50, 100, 200, 400):
            raise ScheduleError("replacement pool size must be D0 or an exact locked tier")
        if len(replacement) == 40 and replacement != official:
            raise ScheduleError("D0 replacement pool must reuse the same 40 official rows")
        for name, pool in (("fixed", official), ("replacement", replacement)):
            try:
                unique_count = len(set(pool))
            except TypeError as exc:
                raise ScheduleError(f"{name} row keys must be hashable") from exc
            if unique_count != len(pool):
                raise ScheduleError(f"{name} row pool contains duplicate row keys")


def build_epoch_schedule(
    seed: int,
    fold: int,
    epoch: int,
    official_rows_by_class: Mapping[int, Sequence[Any]],
    replacement_rows_by_class: Mapping[int, Sequence[Any]],
) -> list[ScheduledPosition]:
    """Build one deterministic 7,920-position epoch using hash-sorted slots."""
    if not isinstance(seed, int) or not isinstance(fold, int) or fold not in range(N_FOLDS):
        raise ScheduleError("seed and fold must be integers; fold must be 0..4")
    if epoch not in (1, 2, 3):
        raise ScheduleError("S1 epochs are exactly 1, 2, and 3")
    _validate_row_pools(official_rows_by_class, replacement_rows_by_class)

    slot_records: list[tuple[str, str, int, int]] = []
    for block, slot_count in (("F", FIXED_PER_CLASS), ("R", REPLACEMENT_PER_CLASS)):
        for class_index in range(N_CLASSES):
            for slot in range(slot_count):
                digest = canonical_hash(["S1", seed, fold, epoch, block, class_index, slot])
                slot_records.append((digest, block, class_index, slot))
    slot_records.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
    if len(slot_records) != POSITIONS_PER_EPOCH:
        raise AssertionError("locked epoch position count changed")

    row_orders: dict[tuple[str, int, int], list[int]] = {}
    pools: dict[tuple[str, int], Sequence[Any]] = {}
    for block, rows_by_class in (
        ("F", official_rows_by_class),
        ("R", replacement_rows_by_class),
    ):
        for class_index in range(N_CLASSES):
            pool = list(rows_by_class[class_index])
            pools[(block, class_index)] = pool
            cycle_count = math.ceil((FIXED_PER_CLASS if block == "F" else REPLACEMENT_PER_CLASS) / len(pool))
            for cycle in range(cycle_count):
                row_orders[(block, class_index, cycle)] = sorted(
                    range(len(pool)),
                    key=lambda index: (
                        canonical_hash(["row", seed, fold, epoch, block, class_index, cycle, index]),
                        index,
                    ),
                )

    position_counts: Counter[tuple[str, int]] = Counter()
    result: list[ScheduledPosition] = []
    for position_index, (digest, block, class_index, slot) in enumerate(slot_records):
        occurrence = position_counts[(block, class_index)]
        position_counts[(block, class_index)] += 1
        pool = pools[(block, class_index)]
        cycle, within_cycle = divmod(occurrence, len(pool))
        row_index = pool[row_orders[(block, class_index, cycle)][within_cycle]]
        within_update = position_index % EFFECTIVE_BATCH
        result.append(
            ScheduledPosition(
                epoch=epoch,
                block=block,
                class_index=class_index,
                slot=slot,
                row_index=row_index,
                update_index=position_index // EFFECTIVE_BATCH,
                microbatch_index=within_update // MICRO_BATCH,
                position_hash=digest,
            )
        )

    if len(result) != POSITIONS_PER_EPOCH or set(position_counts.values()) != {
        FIXED_PER_CLASS,
        REPLACEMENT_PER_CLASS,
    }:
        raise AssertionError("schedule is missing a locked class or block slot")
    if result[-1].update_index != UPDATES_PER_EPOCH - 1 or len(result) % EFFECTIVE_BATCH:
        raise AssertionError("epoch does not pack into exactly 220 effective updates")
    return result


def build_fit_schedule(
    seed: int,
    fold: int,
    official_rows_by_class: Mapping[int, Sequence[Any]],
    replacement_rows_by_class: Mapping[int, Sequence[Any]],
) -> list[ScheduledPosition]:
    positions: list[ScheduledPosition] = []
    for epoch in (1, 2, 3):
        positions.extend(
            build_epoch_schedule(
                seed,
                fold,
                epoch,
                official_rows_by_class,
                replacement_rows_by_class,
            )
        )
    if len(positions) != POSITIONS_PER_FIT:
        raise AssertionError("fit schedule must contain exactly 23,760 positions")
    return positions


def verify_weighted_gradient_accumulation(seed: int = 20261207) -> dict[str, Any]:
    """Compare 9 uneven-source FP32 microbatches with one logical 36-row update."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    token_values = torch.randn(
        (EFFECTIVE_BATCH, 5, 13), generator=generator, dtype=torch.float32, device="cpu"
    )
    lengths = (torch.arange(EFFECTIVE_BATCH, device="cpu") % 5) + 1
    token_mask = torch.arange(5, device="cpu").unsqueeze(0) < lengths.unsqueeze(1)
    mask_values = token_mask.to(dtype=torch.float32).unsqueeze(-1)
    x = (token_values * mask_values).sum(dim=1) / mask_values.sum(dim=1).clamp_min(1.0)
    labels = torch.randint(0, N_CLASSES, (EFFECTIVE_BATCH,), generator=generator, device="cpu")
    initial_weight = torch.randn((N_CLASSES, 13), generator=generator, dtype=torch.float32) * 0.1
    initial_bias = torch.randn((N_CLASSES,), generator=generator, dtype=torch.float32) * 0.1

    fixed_counts = (0, 1, 3, 0, 2, 0, 1, 0, 0)
    source_is_fixed = torch.tensor(
        [index < count for count in fixed_counts for index in range(MICRO_BATCH)],
        dtype=torch.bool,
        device="cpu",
    )
    if int(source_is_fixed.sum()) == 0 or int(source_is_fixed.sum()) == EFFECTIVE_BATCH:
        raise AssertionError("synthetic update must mix fixed and replacement positions")
    if len(set(fixed_counts)) == 1:
        raise AssertionError("microbatch source mixtures must be deliberately uneven")
    weights = torch.where(
        source_is_fixed,
        torch.tensor(float(position_weight("F")), dtype=torch.float32),
        torch.tensor(float(position_weight("R")), dtype=torch.float32),
    ) * UPDATES_PER_EPOCH

    full_weight = initial_weight.clone().requires_grad_(True)
    full_bias = initial_bias.clone().requires_grad_(True)
    full_logits = torch_f.linear(x, full_weight, full_bias)
    full_loss = (torch_f.cross_entropy(full_logits, labels, reduction="none") * weights).sum()
    full_loss.backward()
    full_gradient = torch.cat((full_weight.grad.reshape(-1), full_bias.grad.reshape(-1)))

    micro_weight = initial_weight.clone().requires_grad_(True)
    micro_bias = initial_bias.clone().requires_grad_(True)
    for microbatch in range(ACCUMULATION):
        start = microbatch * MICRO_BATCH
        stop = start + MICRO_BATCH
        micro_logits = torch_f.linear(x[start:stop], micro_weight, micro_bias)
        micro_loss = (
            torch_f.cross_entropy(micro_logits, labels[start:stop], reduction="none")
            * weights[start:stop]
        ).sum()
        micro_loss.backward()
    accumulated_gradient = torch.cat((micro_weight.grad.reshape(-1), micro_bias.grad.reshape(-1)))

    absolute = (accumulated_gradient - full_gradient).abs()
    max_abs = float(absolute.max().item())
    reference_scale = max(float(full_gradient.abs().max().item()), 1e-12)
    max_rel = max_abs / reference_scale
    if not torch.allclose(accumulated_gradient, full_gradient, atol=1e-6, rtol=1e-5):
        raise AssertionError("weighted gradients fail torch.allclose(atol=1e-6, rtol=1e-5)")
    if max_abs > 1e-6 or max_rel > 1e-5:
        raise AssertionError(f"weighted gradient accumulation mismatch: abs={max_abs}, rel={max_rel}")
    return {
        "device": "cpu",
        "dtype": "float32",
        "logical_positions": EFFECTIVE_BATCH,
        "synthetic_tokens_per_position": 5,
        "attention_mask_applied": True,
        "padded_token_slots": int((~token_mask).sum().item()),
        "microbatches": ACCUMULATION,
        "positions_per_microbatch": MICRO_BATCH,
        "fixed_positions_per_microbatch": list(fixed_counts),
        "fixed_positions": int(source_is_fixed.sum().item()),
        "replacement_positions": int((~source_is_fixed).sum().item()),
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "relative_error_scale": "max_abs_diff / max(max_abs(logical_gradient), 1e-12)",
        "atol": 1e-6,
        "rtol": 1e-5,
        "renormalization": "none",
    }


@dataclass(frozen=True)
class PromptComponent:
    """A whole-component input containing member digests and stratum counts."""

    member_hashes: tuple[str, ...]
    stratum_counts: Mapping[str, int]

    @property
    def size(self) -> int:
        return len(self.member_hashes)


def component_order_key(component: PromptComponent) -> tuple[str, tuple[str, ...]]:
    members = tuple(sorted(component.member_hashes))
    digest = canonical_hash(["S1-v1", list(members)])
    return digest, members


def _ordered_components(components: Sequence[PromptComponent]) -> list[PromptComponent]:
    ordered = sorted(components, key=component_order_key)
    all_members: set[str] = set()
    for component in ordered:
        if not component.member_hashes:
            raise TierSolverError("empty connected component")
        if len(set(component.member_hashes)) != component.size:
            raise TierSolverError("duplicate member within a component")
        for member in component.member_hashes:
            if not isinstance(member, str) or PROMPT_HASH_RE.fullmatch(member) is None:
                raise TierSolverError("component members must be lowercase SHA-256 digests")
            if member in all_members:
                raise TierSolverError("a prompt member appears in more than one component")
            all_members.add(member)
        counts = component.stratum_counts
        if not isinstance(counts, Mapping) or not counts:
            raise TierSolverError("each component needs frozen stratum counts")
        if any(not isinstance(key, str) or not key for key in counts):
            raise TierSolverError("stratum labels must be nonempty strings")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in counts.values()):
            raise TierSolverError("stratum counts must be nonnegative integers")
        if sum(counts.values()) != component.size:
            raise TierSolverError("component stratum counts must sum to its member count")
    return ordered


def _tier_solver(
    components: Sequence[PromptComponent],
    tiers: Sequence[int],
    *,
    fixed: Mapping[tuple[int, int], int] | None = None,
    balance_equalities: Mapping[int, int] | None = None,
    objective_tier: int | None = None,
):
    """Run one exact-status MILP query. No time limit is supplied."""
    try:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_array
    except ImportError as exc:  # pragma: no cover - the project venv includes SciPy
        raise TierSolverError("scipy.optimize.milp is required for exact tier selection") from exc

    ordered_tiers = tuple(sorted(tiers))
    n_components = len(components)
    if not ordered_tiers or n_components == 0:
        return None
    total_n = sum(component.size for component in components)
    strata = tuple(sorted({key for component in components for key in component.stratum_counts}))
    stratum_totals = {
        stratum: sum(component.stratum_counts.get(stratum, 0) for component in components)
        for stratum in strata
    }
    x_index = {
        (tier, component_index): tier_index * n_components + component_index
        for tier_index, tier in enumerate(ordered_tiers)
        for component_index in range(n_components)
    }
    n_x = len(x_index)
    d_index: dict[tuple[int, str], int] = {}
    if balance_equalities is not None or objective_tier is not None:
        for tier in ordered_tiers:
            for stratum in strata:
                d_index[(tier, stratum)] = n_x + len(d_index)
    n_variables = n_x + len(d_index)
    rows: list[dict[int, float]] = []
    lows: list[float] = []
    highs: list[float] = []

    def add_constraint(coefficients: Mapping[int, float], low: float, high: float) -> None:
        rows.append(dict(coefficients))
        lows.append(float(low))
        highs.append(float(high))

    for tier in ordered_tiers:
        add_constraint(
            {x_index[(tier, i)]: component.size for i, component in enumerate(components)},
            tier,
            tier,
        )
    for lower, upper in zip(ordered_tiers, ordered_tiers[1:]):
        for i in range(n_components):
            add_constraint({x_index[(lower, i)]: 1, x_index[(upper, i)]: -1}, -np.inf, 0)

    if d_index:
        for tier in ordered_tiers:
            for stratum in strata:
                indices = {
                    x_index[(tier, i)]: -total_n * component.stratum_counts.get(stratum, 0)
                    for i, component in enumerate(components)
                    if component.stratum_counts.get(stratum, 0)
                }
                target = tier * stratum_totals[stratum]
                positive = dict(indices)
                positive[d_index[(tier, stratum)]] = 1
                add_constraint(positive, -target, np.inf)
                negative = {index: -value for index, value in indices.items()}
                negative[d_index[(tier, stratum)]] = 1
                add_constraint(negative, target, np.inf)
        for tier, value in (balance_equalities or {}).items():
            if tier not in ordered_tiers:
                raise TierSolverError("imbalance objective references an unknown tier")
            add_constraint(
                {d_index[(tier, stratum)]: 1 for stratum in strata},
                value,
                value,
            )

    row_indices: list[int] = []
    column_indices: list[int] = []
    data: list[float] = []
    for row_index, coefficients in enumerate(rows):
        for column_index, value in coefficients.items():
            if value:
                row_indices.append(row_index)
                column_indices.append(column_index)
                data.append(float(value))
    matrix = coo_array(
        (data, (row_indices, column_indices)), shape=(len(rows), n_variables)
    ).tocsc()
    constraints = LinearConstraint(matrix, np.asarray(lows), np.asarray(highs))

    lower_bounds = np.zeros(n_variables, dtype=np.float64)
    upper_bounds = np.full(n_variables, np.inf, dtype=np.float64)
    integrality = np.zeros(n_variables, dtype=np.int32)
    for index in range(n_x):
        upper_bounds[index] = 1
        integrality[index] = 1
    for (tier, component_index), value in (fixed or {}).items():
        if (tier, component_index) not in x_index or value not in (0, 1):
            raise TierSolverError("invalid fixed tier-membership decision")
        index = x_index[(tier, component_index)]
        lower_bounds[index] = value
        upper_bounds[index] = value

    objective = np.zeros(n_variables, dtype=np.float64)
    if objective_tier is not None:
        if objective_tier not in ordered_tiers:
            raise TierSolverError("imbalance objective references an unknown tier")
        for stratum in strata:
            objective[d_index[(objective_tier, stratum)]] = 1
    try:
        result = milp(
            c=objective,
            integrality=integrality,
            bounds=Bounds(lower_bounds, upper_bounds),
            constraints=constraints,
            options={"mip_rel_gap": 0.0},
        )
    except Exception as exc:  # pragma: no cover - defensive solver boundary
        raise TierSolverError(f"exact tier solver failed: {type(exc).__name__}") from exc
    if result.status == 2:
        return None
    if result.status != 0 or result.x is None:
        raise TierSolverError(
            f"exact tier solver did not prove feasibility/optimality (status={result.status})"
        )
    x_values = result.x[:n_x]
    if np.max(np.abs(x_values - np.rint(x_values)), initial=0.0) > 1e-7:
        raise TierSolverError("integer solver returned a fractional component membership")
    if np.any(np.rint(x_values) < 0) or np.any(np.rint(x_values) > 1):
        raise TierSolverError("integer solver returned an invalid binary membership")
    memberships = {
        key: int(round(float(result.x[index]))) for key, index in x_index.items()
    }
    for tier in ordered_tiers:
        exact_size = sum(
            components[i].size * memberships[(tier, i)] for i in range(n_components)
        )
        if exact_size != tier:
            raise TierSolverError("integer solution failed exact-size revalidation")
    for lower, upper in zip(ordered_tiers, ordered_tiers[1:]):
        if any(memberships[(lower, i)] > memberships[(upper, i)] for i in range(n_components)):
            raise TierSolverError("integer solution failed nested-membership revalidation")
    return {"memberships": memberships, "result": result, "x_index": x_index, "strata": strata}


def _exact_imbalance(
    components: Sequence[PromptComponent],
    tier: int,
    memberships: Mapping[tuple[int, int], int],
) -> int:
    total_n = sum(component.size for component in components)
    strata = {key for component in components for key in component.stratum_counts}
    total_by_stratum = {
        key: sum(component.stratum_counts.get(key, 0) for component in components)
        for key in strata
    }
    selected_by_stratum = {
        key: sum(
            component.stratum_counts.get(key, 0) * memberships[(tier, i)]
            for i, component in enumerate(components)
        )
        for key in strata
    }
    return sum(
        abs(total_n * selected_by_stratum[key] - tier * total_by_stratum[key])
        for key in strata
    )


def select_nested_tiers(
    components: Sequence[PromptComponent],
    candidate_sizes: Sequence[int] = DEFAULT_TIERS,
    *,
    expected_n: int | None = None,
    funded_sizes: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Select the largest exact whole-component tier and optimize a nested chain.

    Tier feasibility and all tie breaks use a binary integer solver with no time
    limit. `funded_sizes` must contain tiers whose D0+Dk caps were verified before
    binding; omitting it plans no tier. Solver errors or non-optimal statuses raise
    instead of becoming a skip.
    """
    ordered = _ordered_components(components)
    sizes = tuple(sorted(set(candidate_sizes)))
    if any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in sizes):
        raise TierSolverError("candidate tier sizes must be positive integers")
    funded = set() if funded_sizes is None else set(funded_sizes)
    if any(isinstance(size, bool) or not isinstance(size, int) for size in funded):
        raise TierSolverError("funded tier sizes must be integers")
    if not funded.issubset(set(sizes)):
        raise TierSolverError("funded tiers must be in the candidate tier set")
    if expected_n is not None and expected_n != sum(component.size for component in ordered):
        raise TierSolverError("component members do not match the frozen admitted N")
    total_n = sum(component.size for component in ordered)
    skip_reasons: dict[int, str] = {}
    primary: int | None = None
    for tier in reversed(sizes):
        if tier > total_n:
            skip_reasons[tier] = "N_BELOW_TIER"
            continue
        if tier not in funded:
            skip_reasons[tier] = "RESOURCE_CAP_NOT_VERIFIED"
            continue
        trial = _tier_solver(ordered, (tier,))
        if trial is None:
            skip_reasons[tier] = "NO_WHOLE_COMPONENT_SUBSET"
            continue
        primary = tier
        break

    if primary is None:
        for tier in sizes:
            if tier <= total_n and tier not in skip_reasons:
                skip_reasons[tier] = (
                    "RESOURCE_CAP_NOT_VERIFIED" if tier not in funded else "NO_WHOLE_COMPONENT_SUBSET"
                )
        return {
            "admitted_n": total_n,
            "primary_tier": None,
            "selected_tiers": {},
            "selected_component_counts": {},
            "stratum_counts": {},
            "imbalance_by_tier": {},
            "skipped_tiers": {f"D{key}": skip_reasons[key] for key in sorted(skip_reasons)},
            "resource_cap_verified": funded_sizes is not None,
            "funded_tiers": [f"D{tier}" for tier in sorted(funded)],
            "solver": "scipy.optimize.milp/HiGHS; integer solution revalidated; no time limit",
        }

    selected_tiers = [primary]
    for tier in sorted((value for value in sizes if value < primary), reverse=True):
        if tier > total_n:
            skip_reasons[tier] = "N_BELOW_TIER"
            continue
        if tier not in funded:
            skip_reasons[tier] = "RESOURCE_CAP_NOT_VERIFIED"
            continue
        trial_tiers = tuple(sorted((*selected_tiers, tier)))
        trial = _tier_solver(ordered, trial_tiers)
        if trial is None:
            skip_reasons[tier] = "NO_NESTED_WHOLE_COMPONENT_SUBSET"
        else:
            selected_tiers.append(tier)
    selected_tiers.sort()

    balance_equalities: dict[int, int] = {}
    for tier in reversed(selected_tiers):
        optimized = _tier_solver(
            ordered,
            selected_tiers,
            balance_equalities=balance_equalities,
            objective_tier=tier,
        )
        if optimized is None:
            raise TierSolverError("tier became infeasible while locking exact imbalance objectives")
        value = _exact_imbalance(ordered, tier, optimized["memberships"])
        solver_value = float(optimized["result"].fun)
        if abs(solver_value - value) > 1e-6:
            raise TierSolverError("MILP imbalance objective failed exact integer revalidation")
        balance_equalities[tier] = value

    fixed: dict[tuple[int, int], int] = {}
    for tier in reversed(selected_tiers):
        for component_index, component in enumerate(ordered):
            key = (tier, component_index)
            if key in fixed:
                continue
            selected_size = sum(
                ordered[i].size
                for i in range(len(ordered))
                if fixed.get((tier, i)) == 1
            )
            undecided_capacity = sum(
                ordered[i].size
                for i in range(len(ordered))
                if (tier, i) not in fixed
            )
            if selected_size == tier:
                fixed[key] = 0
                continue
            if selected_size + undecided_capacity == tier:
                fixed[key] = 1
                continue
            trial_fixed = dict(fixed)
            trial_fixed[key] = 1
            trial = _tier_solver(
                ordered,
                selected_tiers,
                fixed=trial_fixed,
                balance_equalities=balance_equalities,
            )
            fixed[key] = 0 if trial is None else 1

    final = _tier_solver(
        ordered,
        selected_tiers,
        fixed=fixed,
        balance_equalities=balance_equalities,
    )
    if final is None:
        raise TierSolverError("lexicographic component tie break lost a feasible solution")
    memberships = final["memberships"]
    for tier, expected_imbalance in balance_equalities.items():
        if _exact_imbalance(ordered, tier, memberships) != expected_imbalance:
            raise TierSolverError("final component membership failed exact imbalance revalidation")

    tier_members: dict[str, list[str]] = {}
    component_counts: dict[str, int] = {}
    strata_report: dict[str, dict[str, int]] = {}
    imbalance_report: dict[str, int] = {}
    for tier in selected_tiers:
        included = [
            component
            for index, component in enumerate(ordered)
            if memberships[(tier, index)] == 1
        ]
        names = f"D{tier}"
        tier_members[names] = [member for component in included for member in sorted(component.member_hashes)]
        component_counts[names] = len(included)
        strata_report[names] = {
            stratum: sum(component.stratum_counts.get(stratum, 0) for component in included)
            for stratum in sorted({key for component in ordered for key in component.stratum_counts})
        }
        imbalance_report[names] = _exact_imbalance(ordered, tier, memberships)
    return {
        "admitted_n": total_n,
        "primary_tier": f"D{primary}",
        "selected_tiers": tier_members,
        "selected_component_counts": component_counts,
        "stratum_counts": strata_report,
        "imbalance_by_tier": imbalance_report,
        "skipped_tiers": {f"D{key}": skip_reasons[key] for key in sorted(skip_reasons)},
        "resource_cap_verified": funded_sizes is not None,
        "funded_tiers": [f"D{tier}" for tier in sorted(funded)],
        "component_order_sha256": hashlib.sha256(
            canonical_json_bytes([component_order_key(component)[0] for component in ordered])
        ).hexdigest(),
        "solver": "scipy.optimize.milp/HiGHS; integer solution revalidated; no time limit",
    }


def rank_prompt_ids(prompt_ids: Sequence[str]) -> dict[str, int]:
    """Sort the 50 raw identifiers once by Unicode code points and assign ranks."""
    if len(prompt_ids) != N_PROMPTS or any(not isinstance(value, str) for value in prompt_ids):
        raise ValueError("exactly 50 raw string prompt identifiers are required")
    if len(set(prompt_ids)) != N_PROMPTS:
        raise ValueError("prompt identifiers must be unique")
    # Deliberately sort raw strings exactly once; all later joins use integer ranks.
    ordered_raw_ids = sorted(prompt_ids)
    return {raw_identifier: rank for rank, raw_identifier in enumerate(ordered_raw_ids)}


def bootstrap_draw_matrix() -> tuple[np.ndarray, str]:
    generator = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = generator.integers(0, N_PROMPTS, size=(BOOTSTRAP_DRAWS, N_PROMPTS), dtype=np.int64)
    canonical_bytes = np.asarray(draws, dtype="<i8", order="C").tobytes(order="C")
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    if digest != BOOTSTRAP_SHA256:
        raise AssertionError(f"bootstrap draw matrix digest mismatch: {digest}")
    return draws, digest


def stable_softmax_fp64(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_CLASSES:
        raise ValueError("logits must have shape (rows, 18)")
    if not np.isfinite(values).all():
        raise ValueError("logits must be finite")
    shifted = values - np.max(values, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    denominator = exponentials.sum(axis=1, keepdims=True, dtype=np.float64)
    probabilities = exponentials / denominator
    if not np.isfinite(probabilities).all() or not np.allclose(
        probabilities.sum(axis=1, dtype=np.float64), 1.0, atol=1e-14, rtol=1e-14
    ):
        raise AssertionError("stable FP64 softmax produced invalid probabilities")
    return probabilities


def average_two_seed_logits(seed_logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = np.asarray(seed_logits)
    if values.shape != (N_SEEDS, N_ROWS, N_CLASSES):
        raise ValueError("two-seed logits must have shape (2, 900, 18)")
    if not np.isfinite(values).all():
        raise ValueError("seed logits must be finite")
    # Cast before addition so even FP32 source logits are averaged in FP64.
    averaged = (values[0].astype(np.float64) + values[1].astype(np.float64)) / 2.0
    probabilities = stable_softmax_fp64(averaged)
    winners = np.argmax(averaged, axis=1).astype(np.int64)
    return averaged, probabilities, winners


def _logsumexp_rows(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    maximum = np.max(values, axis=1)
    return maximum + np.log(np.exp(values - maximum[:, None]).sum(axis=1, dtype=np.float64))


def _classification_metrics(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    values = np.asarray(logits, dtype=np.float64)
    targets = np.asarray(labels, dtype=np.int64)
    if values.shape != (len(targets), N_CLASSES):
        raise ValueError("logits and labels are not aligned")
    if np.any(targets < 0) or np.any(targets >= N_CLASSES):
        raise ValueError("labels must use canonical class indices 0..17")
    winners = np.argmax(values, axis=1).astype(np.int64)
    confusion = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    np.add.at(confusion, (targets, winners), 1)
    supports = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    true_positives = np.diag(confusion)
    recalls: list[float | None] = [
        float(true_positives[index] / supports[index]) if supports[index] else None
        for index in range(N_CLASSES)
    ]
    class_f1: list[float] = []
    for index in range(N_CLASSES):
        denominator = 2 * true_positives[index] + (predicted[index] - true_positives[index]) + (
            supports[index] - true_positives[index]
        )
        class_f1.append(float(2 * true_positives[index] / denominator) if denominator else 0.0)
    per_row_nll = _logsumexp_rows(values) - values[np.arange(len(targets)), targets]
    ba18 = float(np.mean([value for value in recalls if value is not None])) if np.all(supports) else None
    return {
        "rows": int(len(targets)),
        "hits": int((winners == targets).sum()),
        "accuracy": float((winners == targets).mean()) if len(targets) else None,
        "BA18": ba18,
        "LL": float(per_row_nll.mean()) if len(targets) else None,
        "Macro-F1": float(np.mean(class_f1)) if len(targets) else None,
        "per_class_recalls": recalls,
        "class_supports": supports.astype(int).tolist(),
        "predicted_counts": predicted.astype(int).tolist(),
        "confusion_matrix": confusion.astype(int).tolist(),
        "winners": winners,
        "per_row_nll": per_row_nll,
    }


def _switch_summary(
    baseline_winners: np.ndarray, candidate_winners: np.ndarray, labels: np.ndarray
) -> dict[str, int]:
    baseline_correct = baseline_winners == labels
    candidate_correct = candidate_winners == labels
    rescues = int((~baseline_correct & candidate_correct).sum())
    losses = int((baseline_correct & ~candidate_correct).sum())
    wrong_to_wrong = int(
        (~baseline_correct & ~candidate_correct & (baseline_winners != candidate_winners)).sum()
    )
    unchanged = int((baseline_winners == candidate_winners).sum())
    net = int(candidate_correct.sum() - baseline_correct.sum())
    if rescues - losses != net:
        raise AssertionError("rescues minus losses must equal net hits")
    return {
        "rescues": rescues,
        "losses": losses,
        "wrong_to_wrong": wrong_to_wrong,
        "unchanged_winner": unchanged,
        "net_hits": net,
    }


def _paired_prompt_bootstrap(
    row_net_hits: np.ndarray,
    row_nll_delta: np.ndarray,
    prompt_ranks: np.ndarray,
    draws: np.ndarray,
) -> dict[str, Any]:
    net_by_prompt = np.bincount(
        prompt_ranks, weights=row_net_hits.astype(np.float64), minlength=N_PROMPTS
    )
    ll_by_prompt = np.bincount(
        prompt_ranks, weights=row_nll_delta.astype(np.float64), minlength=N_PROMPTS
    )
    draw_net = net_by_prompt[draws].sum(axis=1, dtype=np.float64) / N_ROWS
    draw_ll = ll_by_prompt[draws].sum(axis=1, dtype=np.float64) / N_ROWS
    return {
        "delta_BA18_CI95": np.quantile(draw_net, [0.025, 0.975], method="linear").tolist(),
        "delta_LL_CI95": np.quantile(draw_ll, [0.025, 0.975], method="linear").tolist(),
        "draws_positive_net": int((draw_net > 0).sum()),
        "draws_zero_net": int((draw_net == 0).sum()),
        "draws_negative_net": int((draw_net < 0).sum()),
        "draws": BOOTSTRAP_DRAWS,
        "unit": "whole prompt, paired, all 18 rows",
        "normalization_rows": N_ROWS,
    }


def _length_quartile_metrics(
    baseline_logits: np.ndarray,
    candidate_logits: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    validation_lengths: np.ndarray,
    training_lengths_by_fold: Mapping[int, Sequence[float]],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    baseline_winners = np.argmax(baseline_logits, axis=1)
    candidate_winners = np.argmax(candidate_logits, axis=1)
    pooled_bins = np.full(len(folds), -1, dtype=np.int64)
    for fold in range(N_FOLDS):
        train_lengths = np.asarray(training_lengths_by_fold[fold], dtype=np.float64)
        if train_lengths.shape != (720,) or not np.isfinite(train_lengths).all():
            raise ValueError("each fold's quartiles require exactly 720 finite training lengths")
        cuts = np.quantile(train_lengths, [0.25, 0.5, 0.75], method="linear")
        fold_mask = folds == fold
        # side='left' sends a value equal to a cut into the lower bin.
        bins = np.searchsorted(cuts, validation_lengths, side="left")
        pooled_bins[fold_mask] = bins[fold_mask]
        fold_result: dict[str, Any] = {"training_quartile_cuts": cuts.tolist(), "bins": {}}
        for bin_index in range(4):
            mask = fold_mask & (bins == bin_index)
            if not mask.any():
                fold_result["bins"][str(bin_index)] = {"rows": 0, "BA18": None}
                continue
            base_metrics = _classification_metrics(baseline_logits[mask], labels[mask])
            candidate_metrics = _classification_metrics(candidate_logits[mask], labels[mask])
            switches = _switch_summary(
                baseline_winners[mask], candidate_winners[mask], labels[mask]
            )
            fold_result["bins"][str(bin_index)] = {
                "rows": int(mask.sum()),
                "baseline_hits": base_metrics["hits"],
                "candidate_hits": candidate_metrics["hits"],
                "net_hits": switches["net_hits"],
                "baseline_LL": base_metrics["LL"],
                "candidate_LL": candidate_metrics["LL"],
                "delta_LL": candidate_metrics["LL"] - base_metrics["LL"],
                "baseline_BA18": base_metrics["BA18"],
                "candidate_BA18": candidate_metrics["BA18"],
                "baseline_per_class_recalls": base_metrics["per_class_recalls"],
                "candidate_per_class_recalls": candidate_metrics["per_class_recalls"],
                "switches": switches,
            }
        result[str(fold)] = fold_result
    pooled_result: dict[str, Any] = {}
    for bin_index in range(4):
        mask = pooled_bins == bin_index
        if not mask.any():
            pooled_result[str(bin_index)] = {"rows": 0, "BA18": None}
            continue
        base_metrics = _classification_metrics(baseline_logits[mask], labels[mask])
        candidate_metrics = _classification_metrics(candidate_logits[mask], labels[mask])
        pooled_result[str(bin_index)] = {
            "rows": int(mask.sum()),
            "baseline_hits": base_metrics["hits"],
            "candidate_hits": candidate_metrics["hits"],
            "net_hits": int(candidate_metrics["hits"] - base_metrics["hits"]),
            "baseline_LL": base_metrics["LL"],
            "candidate_LL": candidate_metrics["LL"],
            "delta_LL": candidate_metrics["LL"] - base_metrics["LL"],
            "baseline_BA18": base_metrics["BA18"],
            "candidate_BA18": candidate_metrics["BA18"],
            "baseline_per_class_recalls": base_metrics["per_class_recalls"],
            "candidate_per_class_recalls": candidate_metrics["per_class_recalls"],
            "switches": _switch_summary(
                baseline_winners[mask], candidate_winners[mask], labels[mask]
            ),
        }
    return {"by_fold": result, "pooled_oof": pooled_result}


def evaluate_s1_pair(
    baseline_seed_logits: np.ndarray,
    candidate_seed_logits: np.ndarray,
    labels: Sequence[int],
    prompt_ranks_by_row: Sequence[int],
    folds_by_row: Sequence[int],
    validation_lengths: Sequence[float],
    training_lengths_by_fold: Mapping[int, Sequence[float]],
    *,
    seeds: Sequence[int] = (20261207, 20261208),
    contamination_count: int = 0,
    recalculation_blockers: int = 0,
    bootstrap_draws: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute locked aggregate, paired, fold, seed, switch, length, and gate metrics."""
    baseline_values = np.asarray(baseline_seed_logits)
    candidate_values = np.asarray(candidate_seed_logits)
    if baseline_values.shape != (2, N_ROWS, N_CLASSES) or candidate_values.shape != (
        2,
        N_ROWS,
        N_CLASSES,
    ):
        raise ValueError("both arms require two aligned (900, 18) seed-logit arrays")
    if not np.isfinite(baseline_values).all() or not np.isfinite(candidate_values).all():
        raise ValueError("all raw logits must be finite")
    if len(seeds) != 2:
        raise ValueError("exactly two locked seeds are required")
    y = np.asarray(labels, dtype=np.int64)
    ranks = np.asarray(prompt_ranks_by_row, dtype=np.int64)
    folds = np.asarray(folds_by_row, dtype=np.int64)
    lengths = np.asarray(validation_lengths, dtype=np.float64)
    if any(value.shape != (N_ROWS,) for value in (y, ranks, folds, lengths)):
        raise ValueError("labels, prompt ranks, folds, and lengths must each have 900 rows")
    if set(np.unique(ranks).tolist()) != set(range(N_PROMPTS)):
        raise ValueError("prompt ranks must be integer values 0..49")
    if np.any(np.bincount(ranks, minlength=N_PROMPTS) != N_CLASSES):
        raise ValueError("each ranked prompt must contribute all 18 rows")
    if set(np.unique(folds).tolist()) != set(range(N_FOLDS)) or np.any(
        np.bincount(folds, minlength=N_FOLDS) != 180
    ):
        raise ValueError("each of five outer folds must contribute 180 rows")
    if not np.isfinite(lengths).all() or np.any(lengths < 0):
        raise ValueError("validation lengths must be finite nonnegative code-point counts")
    if contamination_count < 0 or recalculation_blockers < 0:
        raise ValueError("blocker counts must be nonnegative integers")

    baseline_logits, baseline_probabilities, baseline_winners = average_two_seed_logits(
        baseline_values
    )
    candidate_logits, candidate_probabilities, candidate_winners = average_two_seed_logits(
        candidate_values
    )
    # Softmax is computed exactly once after the two raw seed logits are averaged.
    baseline_metrics = _classification_metrics(baseline_logits, y)
    candidate_metrics = _classification_metrics(candidate_logits, y)
    baseline_metrics["probability_row_sums"] = baseline_probabilities.sum(axis=1)
    candidate_metrics["probability_row_sums"] = candidate_probabilities.sum(axis=1)
    switches = _switch_summary(baseline_winners, candidate_winners, y)
    draws, draw_digest = bootstrap_draw_matrix() if bootstrap_draws is None else (bootstrap_draws, None)
    if draws.shape != (BOOTSTRAP_DRAWS, N_PROMPTS) or draws.dtype != np.int64:
        raise ValueError("bootstrap draws must be the shared int64 10,000 x 50 matrix")
    if draw_digest is None:
        canonical = np.asarray(draws, dtype="<i8", order="C").tobytes(order="C")
        draw_digest = hashlib.sha256(canonical).hexdigest()
        if draw_digest != BOOTSTRAP_SHA256:
            raise ValueError("provided bootstrap matrix does not match the locked draw digest")

    seed_results: dict[str, Any] = {}
    seed_nets: list[int] = []
    fold_seed_nets: dict[str, int] = {}
    for seed_index, seed in enumerate(seeds):
        base_seed = _classification_metrics(baseline_values[seed_index], y)
        cand_seed = _classification_metrics(candidate_values[seed_index], y)
        net = int(cand_seed["hits"] - base_seed["hits"])
        seed_nets.append(net)
        seed_row_net = (cand_seed["winners"] == y).astype(np.int64) - (
            base_seed["winners"] == y
        ).astype(np.int64)
        seed_bootstrap = _paired_prompt_bootstrap(
            seed_row_net,
            cand_seed["per_row_nll"] - base_seed["per_row_nll"],
            ranks,
            draws,
        )
        seed_bootstrap["draws_sha256_le_i8_C"] = draw_digest
        seed_results[str(seed)] = {
            "baseline": {key: value for key, value in base_seed.items() if key not in ("winners", "per_row_nll")},
            "candidate": {key: value for key, value in cand_seed.items() if key not in ("winners", "per_row_nll")},
            "net_hits": net,
            "bootstrap": seed_bootstrap,
        }
        for fold in range(N_FOLDS):
            mask = folds == fold
            base_fold = _classification_metrics(baseline_values[seed_index, mask], y[mask])
            cand_fold = _classification_metrics(candidate_values[seed_index, mask], y[mask])
            fold_seed_nets[f"{fold}:{seed}"] = int(cand_fold["hits"] - base_fold["hits"])

    fold_nets: dict[str, int] = {}
    for fold in range(N_FOLDS):
        mask = folds == fold
        base_fold = _classification_metrics(baseline_logits[mask], y[mask])
        cand_fold = _classification_metrics(candidate_logits[mask], y[mask])
        fold_nets[str(fold)] = int(cand_fold["hits"] - base_fold["hits"])
    prompt_net = np.bincount(
        ranks, weights=(candidate_winners == y).astype(np.int64) - (baseline_winners == y).astype(np.int64),
        minlength=N_PROMPTS,
    ).astype(np.int64)
    maximum_prompt_net = int(prompt_net.max())
    best_rank = int(np.flatnonzero(prompt_net == maximum_prompt_net)[0])
    remaining_net = int(switches["net_hits"] - maximum_prompt_net)
    if switches["net_hits"] != int(candidate_metrics["hits"] - baseline_metrics["hits"]):
        raise AssertionError("switch accounting and hit delta disagree")
    if int((np.diag(np.asarray(candidate_metrics["confusion_matrix"])) - np.diag(
        np.asarray(baseline_metrics["confusion_matrix"])
    )).sum()) != switches["net_hits"]:
        raise AssertionError("sum of class true-positive changes does not equal net hits")

    row_net = (candidate_winners == y).astype(np.int64) - (baseline_winners == y).astype(np.int64)
    row_nll_delta = candidate_metrics["per_row_nll"] - baseline_metrics["per_row_nll"]
    bootstrap = _paired_prompt_bootstrap(row_net, row_nll_delta, ranks, draws)
    delta_ba = float(candidate_metrics["BA18"] - baseline_metrics["BA18"])
    delta_ll = float(candidate_metrics["LL"] - baseline_metrics["LL"])
    gate = continuation_gate(
        net_hits=switches["net_hits"],
        seed_net_hits=seed_nets,
        fold_net_hits=list(fold_nets.values()),
        delta_ll=delta_ll,
        delta_ba_ci_low=float(bootstrap["delta_BA18_CI95"][0]),
        contamination_count=contamination_count,
        recalculation_blockers=recalculation_blockers,
    )
    lengths_by_fold = _length_quartile_metrics(
        baseline_logits,
        candidate_logits,
        y,
        folds,
        lengths,
        training_lengths_by_fold,
    )

    def aggregate(metrics: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: value
            for key, value in metrics.items()
            if key not in ("winners", "per_row_nll", "probability_row_sums")
        }

    return {
        "rows": N_ROWS,
        "prompts": N_PROMPTS,
        "baseline": aggregate(baseline_metrics),
        "candidate": aggregate(candidate_metrics),
        "delta": {
            "net_hits": switches["net_hits"],
            "BA18": delta_ba,
            "LL": delta_ll,
            "Macro-F1": float(candidate_metrics["Macro-F1"] - baseline_metrics["Macro-F1"]),
            "per_class_recall": [
                None if candidate_metrics["per_class_recalls"][i] is None else candidate_metrics["per_class_recalls"][i]
                - baseline_metrics["per_class_recalls"][i]
                for i in range(N_CLASSES)
            ],
        },
        "per_seed": seed_results,
        "per_seed_net_hits": seed_nets,
        "per_fold_net_hits": fold_nets,
        "per_fold_seed_net_hits": fold_seed_nets,
        "switches": switches,
        "leave_best_prompt_out": {
            "best_prompt_rank": best_rank,
            "best_prompt_net_hits": maximum_prompt_net,
            "remaining_net_hits": remaining_net,
            "remaining_delta_BA18_over_882": remaining_net / 882.0,
            "positive_prompt_count": int((prompt_net > 0).sum()),
        },
        "length_quartiles": lengths_by_fold,
        "bootstrap": {**bootstrap, "draws_sha256_le_i8_C": draw_digest},
        "history_distance": {
            "baseline_hits_minus_p0_411": baseline_metrics["hits"] - 411,
            "candidate_hits_minus_p0_411": candidate_metrics["hits"] - 411,
            "baseline_hits_minus_C9_406": baseline_metrics["hits"] - 406,
            "candidate_hits_minus_C9_406": candidate_metrics["hits"] - 406,
            "historical_predictions_read": False,
        },
        "continuation_gate": gate,
    }


def continuation_gate(
    *,
    net_hits: int,
    seed_net_hits: Sequence[int],
    fold_net_hits: Sequence[int],
    delta_ll: float,
    delta_ba_ci_low: float,
    contamination_count: int,
    recalculation_blockers: int,
    all_required_unrounded: bool = True,
) -> dict[str, Any]:
    checks = {
        "all_required_unrounded": bool(all_required_unrounded),
        "min_net_hits_ge_9": net_hits >= 9,
        "both_seed_nets_strictly_positive": len(seed_net_hits) == 2
        and all(value > 0 for value in seed_net_hits),
        "at_least_four_nonnegative_folds": sum(value >= 0 for value in fold_net_hits) >= 4,
        "delta_ll_le_0_02": delta_ll <= 0.02,
        "delta_ba_ci_lower_strictly_positive": delta_ba_ci_low > 0,
        "contamination_count_zero": contamination_count == 0,
        "recalculation_blockers_zero": recalculation_blockers == 0,
    }
    return {
        "criteria": checks,
        "criterion_count": len(checks),
        "passed_count": sum(checks.values()),
        "all_pass": all(checks.values()),
        "decision_scope": "further research recommendation only; no automatic launch",
    }


def synthetic_metric_preflight(draws: np.ndarray | None = None) -> dict[str, Any]:
    """Exercise S1 evaluation and all continuation-gate branches on synthetic arrays."""
    raw_ids = [f"synthetic-prompt-{index:02d}" for index in range(N_PROMPTS)]
    rank_by_id = rank_prompt_ids(raw_ids)
    if any(rank_by_id[value] != index for index, value in enumerate(raw_ids)):
        raise AssertionError("synthetic raw identifier order did not map to integer ranks once")
    labels = np.tile(np.arange(N_CLASSES, dtype=np.int64), N_PROMPTS)
    ranks = np.repeat(np.arange(N_PROMPTS, dtype=np.int64), N_CLASSES)
    folds = np.repeat(np.arange(N_PROMPTS, dtype=np.int64) % N_FOLDS, N_CLASSES)
    baseline = np.full((2, N_ROWS, N_CLASSES), -2.0, dtype=np.float32)
    candidate = np.full((2, N_ROWS, N_CLASSES), -2.0, dtype=np.float32)
    baseline[:, np.arange(N_ROWS), labels] = 3.0
    candidate[:, np.arange(N_ROWS), labels] = 3.0
    for rank in range(N_PROMPTS):
        row = rank * N_CLASSES + (rank % N_CLASSES)
        true_label = int(labels[row])
        wrong_label = (true_label + 1) % N_CLASSES
        baseline[:, row, true_label] = -1.0
        baseline[:, row, wrong_label] = 4.0
    training_lengths = {
        fold: np.linspace(50 + fold, 1500 + fold, 720, dtype=np.float64)
        for fold in range(N_FOLDS)
    }
    validation_lengths = np.tile(np.linspace(80, 1800, 18), N_PROMPTS).astype(np.float64)
    if draws is None:
        draws, _ = bootstrap_draw_matrix()
    result = evaluate_s1_pair(
        baseline,
        candidate,
        labels,
        ranks,
        folds,
        validation_lengths,
        training_lengths,
        bootstrap_draws=draws,
    )
    if result["bootstrap"]["draws_sha256_le_i8_C"] != BOOTSTRAP_SHA256:
        raise AssertionError("synthetic evaluation used unexpected bootstrap draws")
    if result["switches"]["rescues"] - result["switches"]["losses"] != result["delta"]["net_hits"]:
        raise AssertionError("synthetic switch identity failed")
    return {
        "baseline_hits": result["baseline"]["hits"],
        "candidate_hits": result["candidate"]["hits"],
        "net_hits": result["delta"]["net_hits"],
        "baseline_BA18": result["baseline"]["BA18"],
        "candidate_BA18": result["candidate"]["BA18"],
        "delta_BA18": result["delta"]["BA18"],
        "baseline_LL": result["baseline"]["LL"],
        "candidate_LL": result["candidate"]["LL"],
        "delta_LL": result["delta"]["LL"],
        "candidate_Macro_F1": result["candidate"]["Macro-F1"],
        "per_class_recall_count": len(result["candidate"]["per_class_recalls"]),
        "per_fold_net_hits": result["per_fold_net_hits"],
        "per_seed_net_hits": result["per_seed_net_hits"],
        "per_seed_bootstrap": {
            seed: result["per_seed"][seed]["bootstrap"] for seed in result["per_seed"]
        },
        "switches": {
            key: result["switches"][key]
            for key in ("rescues", "losses", "wrong_to_wrong", "unchanged_winner", "net_hits")
        },
        "leave_best_prompt_out_remaining_net": result["leave_best_prompt_out"]["remaining_net_hits"],
        "length_fold_count": len(result["length_quartiles"]["by_fold"]),
        "pooled_length_bin_count": len(result["length_quartiles"]["pooled_oof"]),
        "bootstrap": result["bootstrap"],
        "history_distance": result["history_distance"],
        "continuation_gate": result["continuation_gate"],
        "prompt_identifier_strings_written": False,
    }


def _synthetic_components() -> list[PromptComponent]:
    components = []
    strata = ("domain-a|q0", "domain-a|q1", "domain-b|q0", "domain-b|q1")
    for index in range(10):
        members = tuple(
            hashlib.sha256(f"synthetic-member-{index}-{offset}".encode("utf-8")).hexdigest()
            for offset in range(2)
        )
        stratum = strata[index % len(strata)]
        components.append(PromptComponent(members, {stratum: 2}))
    return components


def _synthetic_infeasible_components() -> list[PromptComponent]:
    sizes = (2, 2, 3)
    strata = ("domain-a|q0", "domain-b|q1", "domain-c|q2")
    components = []
    cursor = 0
    for index, size in enumerate(sizes):
        members = tuple(
            hashlib.sha256(f"synthetic-skip-{cursor + offset}".encode("utf-8")).hexdigest()
            for offset in range(size)
        )
        cursor += size
        components.append(PromptComponent(members, {strata[index]: size}))
    return components


def run_synthetic_preflight_checks(registry_sha256: str) -> dict[str, Any]:
    """Run every synthetic check without opening datasets or starting model work."""
    if not isinstance(registry_sha256, str) or len(registry_sha256) != 64:
        raise ValueError("a verified scientific registry digest is required")
    mass = mass_contract()
    tier_schedules: dict[str, Any] = {}
    for name, pool_size in (("D0", 40), ("D50", 50), ("D100", 100), ("D200", 200), ("D400", 400)):
        official = {
            class_index: tuple(("official", class_index, row) for row in range(FIXED_PER_CLASS))
            for class_index in range(N_CLASSES)
        }
        replacement = official if pool_size == 40 else {
            class_index: tuple(("replacement", class_index, row) for row in range(pool_size))
            for class_index in range(N_CLASSES)
        }
        position_count = 0
        fixed_count = 0
        replacement_count = 0
        repeats: Counter[tuple[int, Any]] = Counter()
        for epoch in (1, 2, 3):
            epoch_positions = build_epoch_schedule(
                BOOTSTRAP_SEED, fold=0, epoch=epoch,
                official_rows_by_class=official,
                replacement_rows_by_class=replacement,
            )
            position_count += len(epoch_positions)
            fixed_count += sum(position.block == "F" for position in epoch_positions)
            replacement_count += sum(position.block == "R" for position in epoch_positions)
            repeats.update(
                (position.class_index, position.row_index)
                for position in epoch_positions
                if position.block == "R"
            )
        expected_repeats = 400 // pool_size
        expected_fit_repeats = EPOCHS * expected_repeats
        replacement_repeats = [count for count in repeats.values()]
        if (
            position_count != POSITIONS_PER_FIT
            or fixed_count != EPOCHS * FIXED_PER_CLASS * N_CLASSES
            or replacement_count != EPOCHS * REPLACEMENT_PER_CLASS * N_CLASSES
            or set(replacement_repeats) != {expected_fit_repeats}
        ):
            raise AssertionError(f"synthetic {name} schedule count or repeat mismatch")
        tier_schedules[name] = {
            "positions_per_epoch": POSITIONS_PER_EPOCH,
            "positions_per_fit": position_count,
            "fixed_positions_per_fit": fixed_count,
            "replacement_positions_per_fit": replacement_count,
            "unique_replacement_rows_per_class": pool_size,
            "repeats_per_replacement_row_per_epoch": expected_repeats,
            "repeats_per_replacement_row_per_fit": expected_fit_repeats,
            "total_class_mass": mass["total_mass_per_class"],
        }

    gradient = verify_weighted_gradient_accumulation()
    nested_plan = select_nested_tiers(
        _synthetic_components(),
        (2, 4, 6, 8, 10),
        expected_n=20,
        funded_sizes=(2, 4, 6, 8, 10),
    )
    if nested_plan["primary_tier"] != "D10" or set(nested_plan["selected_tiers"]) != {
        "D2", "D4", "D6", "D8", "D10"
    }:
        raise AssertionError("synthetic whole-component nested tier plan failed")
    for lower, upper in zip((2, 4, 6, 8), (4, 6, 8, 10)):
        if not set(nested_plan["selected_tiers"][f"D{lower}"]).issubset(
            nested_plan["selected_tiers"][f"D{upper}"]
        ):
            raise AssertionError("synthetic tier members are not nested")
    skip_plan = select_nested_tiers(
        _synthetic_infeasible_components(),
        (2, 3, 4),
        expected_n=7,
        funded_sizes=(2, 3, 4),
    )
    if skip_plan["primary_tier"] != "D4" or skip_plan["skipped_tiers"].get("D3") != (
        "NO_NESTED_WHOLE_COMPONENT_SUBSET"
    ):
        raise AssertionError("synthetic infeasible-tier skip was not recorded explicitly")
    draws, draw_digest = bootstrap_draw_matrix()
    metrics = synthetic_metric_preflight(draws)
    if draw_digest != BOOTSTRAP_SHA256 or metrics["continuation_gate"]["passed_count"] != 8:
        raise AssertionError("synthetic bootstrap or continuation-gate preflight failed")
    return {
        "status": "PASS",
        "scope": "synthetic_only",
        "registry_scientific_sha256": registry_sha256,
        "positions": mass,
        "tier_schedules": tier_schedules,
        "gradient_accumulation": gradient,
        "whole_component_tiers": {
            "selected_tiers": sorted(nested_plan["selected_tiers"], key=lambda name: int(name[1:])),
            "selected_prompt_counts": {
                name: len(members) for name, members in nested_plan["selected_tiers"].items()
            },
            "skipped_tiers": nested_plan["skipped_tiers"],
            "skip_test_selected_primary": skip_plan["primary_tier"],
            "skip_test_reasons": skip_plan["skipped_tiers"],
            "membership_written": False,
        },
        "bootstrap_and_metrics": metrics,
        "bootstrap_draw_matrix_calls": 1,
        "bootstrap_draw_matrix_shared": True,
        "bootstrap_draw_matrix_sha256_le_i8_C": draw_digest,
        "gpu_hours": 0,
        "real_training_executed": False,
        "real_scoring_executed": False,
        "protected_data_accessed": False,
    }
