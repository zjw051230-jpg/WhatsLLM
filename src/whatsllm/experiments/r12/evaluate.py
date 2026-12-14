"""R12 probability-space fusion, paired diagnostics, and decision gates."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from whatsllm.schema import CANONICAL_LABELS

from .contracts import (
    R12ContractError,
    safe_json_write,
    safe_numeric_npz_read,
    sha256_bytes,
    verify_oof_alignment,
)

D_WEIGHT = 0.75
M_WEIGHT = 0.25
N_DRAWS = 2000
BOOTSTRAP_SEED = 20261207
EXPECTED_BOOTSTRAP_SHA256 = "e55537e131209dcbb9afaa5983f1a8613c5b63abe3ce0e3320b493e0e87c28ec"
FAMILIES = (
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10),
    (11, 12, 13, 14, 15),
    (16,),
    (17,),
)
GROUPS = (
    (0, 1, 2, 3, 4, 9, 10),
    (5, 6, 7, 8),
    (11, 12, 13, 14, 15, 16, 17),
)
HARD_PANELS = {
    "gemini_flash": (6, 7, 8),
    "gpt_56": (12, 13, 14),
    "glm": (9, 10),
    "glm_vs_claude_fable": (9, 10, 0),
    "non_anthropic_hard": (11, 12, 13, 14, 15, 16, 17),
}


def _validate_probabilities(values: np.ndarray, *, name: str) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 18 or not np.isfinite(p).all() or (p < 0.0).any():
        raise R12ContractError(f"{name} must be finite non-negative 18-class probabilities")
    if not np.allclose(p.sum(axis=1), 1.0, rtol=0.0, atol=1e-10):
        raise R12ContractError(f"{name} rows must sum to one")
    return p


def arithmetic_blend(deberta: np.ndarray, observer: np.ndarray) -> np.ndarray:
    d = _validate_probabilities(deberta, name="DeBERTa probabilities")
    m = _validate_probabilities(observer, name="observer probabilities")
    if d.shape != m.shape:
        raise R12ContractError("probability blend inputs are not row-aligned")
    blended = D_WEIGHT * d + M_WEIGHT * m
    return blended / blended.sum(axis=1, keepdims=True)


def arithmetic_seed_mean(probability_vectors: Sequence[np.ndarray]) -> np.ndarray:
    if not probability_vectors:
        raise R12ContractError("at least one probability vector is required")
    rows = [_validate_probabilities(value, name="seed probabilities") for value in probability_vectors]
    if any(value.shape != rows[0].shape for value in rows[1:]):
        raise R12ContractError("seed probability vectors are not aligned")
    mean = np.mean(np.stack(rows, axis=0), axis=0, dtype=np.float64)
    return mean / mean.sum(axis=1, keepdims=True)


def fuse_seeded_arms(
    deberta_by_seed: Mapping[int, np.ndarray], observer_by_arm: Mapping[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    if len(deberta_by_seed) != 2:
        raise R12ContractError("R12 requires exactly two independent DeBERTa seeds")
    arms: dict[str, dict[str, Any]] = {
        "D": {"by_seed": {int(seed): _validate_probabilities(value, name="D") for seed, value in deberta_by_seed.items()}}
    }
    arms["D"]["mean"] = arithmetic_seed_mean(list(arms["D"]["by_seed"].values()))
    if set(observer_by_arm) != {"R", "P", "C", "S", "Z"}:
        raise R12ContractError("observer predictions must contain the five frozen arms")
    for arm, observer in observer_by_arm.items():
        shared = _validate_probabilities(observer, name=f"M_{arm}")
        per_seed = {int(seed): arithmetic_blend(value, shared) for seed, value in deberta_by_seed.items()}
        arms[arm] = {"by_seed": per_seed, "mean": arithmetic_seed_mean(list(per_seed.values()))}
    return arms


def log_loss(probabilities: np.ndarray, labels: np.ndarray) -> float:
    p = _validate_probabilities(probabilities, name="log-loss probabilities")
    y = np.asarray(labels, dtype=np.int64)
    if y.shape != (len(p),) or (y < 0).any() or (y >= 18).any():
        raise R12ContractError("labels do not align to log-loss probabilities")
    row_losses = per_row_log_loss(p, y)
    return float(np.mean(row_losses, dtype=np.float64))


def per_row_log_loss(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    p = _validate_probabilities(probabilities, name="row log-loss probabilities")
    y = np.asarray(labels, dtype=np.int64)
    if y.shape != (len(p),) or (y < 0).any() or (y >= 18).any():
        raise R12ContractError("labels do not align to row log loss")
    floored = np.maximum(p, 1.0e-15)
    floored = floored / floored.sum(axis=1, keepdims=True, dtype=np.float64)
    return -np.log(floored[np.arange(len(y)), y])


def stable_ranks(probabilities: np.ndarray) -> np.ndarray:
    p = _validate_probabilities(probabilities, name="rank probabilities")
    class_index = np.arange(p.shape[1], dtype=np.int64)
    order = np.empty_like(p, dtype=np.int64)
    for row in range(len(p)):
        order[row] = np.lexsort((class_index, -p[row]))
    ranks = np.empty_like(order)
    ranks[np.arange(len(p))[:, None], order] = np.arange(1, p.shape[1] + 1, dtype=np.int64)
    return ranks


def predictions(probabilities: np.ndarray) -> np.ndarray:
    return stable_ranks(probabilities).argmin(axis=1)


def bootstrap_draws(
    *, prompts_per_draw: int = 50, draws: int = N_DRAWS, seed: int = BOOTSTRAP_SEED
) -> tuple[np.ndarray, str]:
    if prompts_per_draw <= 0 or draws <= 0:
        raise R12ContractError("bootstrap dimensions must be positive")
    rng = np.random.Generator(np.random.PCG64(seed))
    samples = rng.integers(0, prompts_per_draw, size=(draws, prompts_per_draw), dtype=np.int64)
    digest = hashlib.sha256(np.ascontiguousarray(samples, dtype="<i8").tobytes(order="C")).hexdigest()
    if prompts_per_draw == 50 and draws == 2000 and seed == BOOTSTRAP_SEED and digest != EXPECTED_BOOTSTRAP_SHA256:
        raise R12ContractError("fixed R12 bootstrap draw hash mismatch")
    return samples, digest


def paired_prompt_bootstrap(
    prompt_net_hits: Sequence[int], *, draws: np.ndarray | None = None
) -> dict[str, Any]:
    per_prompt = np.asarray(prompt_net_hits, dtype=np.int64)
    if per_prompt.ndim != 1 or per_prompt.size == 0:
        raise R12ContractError("paired bootstrap requires one integer hit delta per prompt")
    if draws is None:
        draws, digest = bootstrap_draws(prompts_per_draw=len(per_prompt))
    else:
        draws = np.asarray(draws, dtype=np.int64)
        digest = hashlib.sha256(np.ascontiguousarray(draws, dtype="<i8").tobytes(order="C")).hexdigest()
    if draws.ndim != 2 or draws.shape[1] != len(per_prompt):
        raise R12ContractError("bootstrap draws do not match the prompt count")
    if draws.size and (draws.min() < 0 or draws.max() >= len(per_prompt)):
        raise R12ContractError("bootstrap draw index is outside the prompt axis")
    samples = per_prompt[draws].sum(axis=1, dtype=np.int64) / (18.0 * len(per_prompt))
    low, high = np.quantile(samples, [0.025, 0.975], method="linear")
    positive = int(np.count_nonzero(samples > 0.0))
    tied = int(np.count_nonzero(samples == 0.0))
    negative = int(np.count_nonzero(samples < 0.0))
    return {
        "estimate_ba_delta": float(per_prompt.sum(dtype=np.int64) / (18.0 * len(per_prompt))),
        "ci_95": [float(low), float(high)],
        "bootstrap_wins": positive,
        "bootstrap_ties": tied,
        "bootstrap_losses": negative,
        "draw_sha256": digest,
        "draw_count": int(len(draws)),
    }


def per_prompt_hit_deltas(
    y_true: np.ndarray, prompt_ids: Sequence[str], pred_a: np.ndarray, pred_b: np.ndarray
) -> tuple[list[str], np.ndarray]:
    labels = np.asarray(y_true, dtype=np.int64)
    left = np.asarray(pred_a, dtype=np.int64)
    right = np.asarray(pred_b, dtype=np.int64)
    prompts = np.asarray(list(map(str, prompt_ids)), dtype=str)
    if labels.shape != left.shape or labels.shape != right.shape or labels.shape != prompts.shape:
        raise R12ContractError("paired prompt hit inputs have different row counts")
    unique = sorted(set(prompts.tolist()))
    deltas = np.asarray(
        [np.count_nonzero((right[prompts == prompt] == labels[prompts == prompt])) -
         np.count_nonzero((left[prompts == prompt] == labels[prompts == prompt])) for prompt in unique],
        dtype=np.int64,
    )
    return unique, deltas


def row_metrics(probabilities: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    p = _validate_probabilities(probabilities, name="metric probabilities")
    y = np.asarray(labels, dtype=np.int64)
    if y.shape != (len(p),) or (y < 0).any() or (y >= 18).any():
        raise R12ContractError("metric labels do not align to probabilities")
    pred = predictions(p)
    confusion = np.zeros((18, 18), dtype=np.int64)
    np.add.at(confusion, (y, pred), 1)
    denominators = confusion.sum(axis=1)
    if np.any(denominators == 0):
        raise R12ContractError("BA18 requires all 18 classes")
    recalls = np.diag(confusion) / denominators
    f1 = np.zeros(18, dtype=np.float64)
    for label in range(18):
        tp = confusion[label, label]
        fp = confusion[:, label].sum() - tp
        fn = confusion[label].sum() - tp
        denom = 2 * tp + fp + fn
        f1[label] = (2 * tp / denom) if denom else 0.0
    return {
        "rows": int(len(y)),
        "hits": int(np.count_nonzero(pred == y)),
        "ba18": float(recalls.mean(dtype=np.float64)),
        "log_loss": log_loss(p, y),
        "macro_f1": float(f1.mean(dtype=np.float64)),
        "class_recall": recalls.tolist(),
        "class_denominators": denominators.astype(int).tolist(),
        "confusion": confusion,
        "predicted": pred,
        "ranks": stable_ranks(p),
    }


def switch_taxonomy(
    y_true: np.ndarray, r_probabilities: np.ndarray, p_probabilities: np.ndarray
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    r = _validate_probabilities(r_probabilities, name="R probabilities")
    p = _validate_probabilities(p_probabilities, name="P probabilities")
    if y.shape != (len(r),) or p.shape != r.shape:
        raise R12ContractError("switch inputs are not row-aligned")
    rp, pp = predictions(r), predictions(p)
    changed = rp != pp
    rescue = changed & (rp != y) & (pp == y)
    loss = changed & (rp == y) & (pp != y)
    wrong_to_wrong = changed & (rp != y) & (pp != y)
    unchanged = ~changed
    rank_r = stable_ranks(r)[np.arange(len(y)), y]
    rank_p = stable_ranks(p)[np.arange(len(y)), y]
    out_top3_rescue = (rank_r > 3) & (pp == y)
    top1_to_out_top3_loss = (rp == y) & (rank_p > 3)
    r_correct = rp == y
    p_correct = pp == y
    ll_r = per_row_log_loss(r, y)
    ll_p = per_row_log_loss(p, y)
    return {
        "rescues": int(rescue.sum()),
        "losses": int(loss.sum()),
        "wrong_to_wrong": int(wrong_to_wrong.sum()),
        "unchanged": int(unchanged.sum()),
        "switched": int(changed.sum()),
        "switch_taxonomy_sum": int(rescue.sum() + loss.sum() + wrong_to_wrong.sum()),
        "net_hits": int(rescue.sum() - loss.sum()),
        "out_of_top3_rescues": int(out_top3_rescue.sum()),
        "top1_to_out_of_top3_losses": int(top1_to_out_top3_loss.sum()),
        "switched_ll_delta_contribution_per_row": float((ll_p[changed].sum() - ll_r[changed].sum()) / len(y)),
        "unchanged_ll_delta_contribution_per_row": float((ll_p[unchanged].sum() - ll_r[unchanged].sum()) / len(y)),
        "switched_ll_delta_mean": float((ll_p[changed] - ll_r[changed]).mean()) if changed.any() else 0.0,
        "unchanged_ll_delta_mean": float((ll_p[unchanged] - ll_r[unchanged]).mean()) if unchanged.any() else 0.0,
        "R_correct_to_P_correct": int(np.count_nonzero(r_correct & p_correct)),
        "R_wrong_to_P_correct": int(np.count_nonzero(~r_correct & p_correct)),
        "R_correct_to_P_wrong": int(np.count_nonzero(r_correct & ~p_correct)),
        "R_wrong_to_P_wrong": int(np.count_nonzero(~r_correct & ~p_correct)),
    }


def error_taxonomy(y_true: np.ndarray, predicted: np.ndarray) -> dict[str, int]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(predicted, dtype=np.int64)
    if y.shape != p.shape or y.ndim != 1 or np.any(y < 0) or np.any(y >= 18) or np.any(p < 0) or np.any(p >= 18):
        raise R12ContractError("error taxonomy received invalid class indices")
    same_family = np.zeros((18, 18), dtype=bool)
    same_group = np.zeros((18, 18), dtype=bool)
    for family in FAMILIES:
        same_family[np.ix_(family, family)] = True
    for group in GROUPS:
        same_group[np.ix_(group, group)] = True
    wrong = y != p
    same_vendor = wrong & same_family[y, p]
    same_group_other_vendor = wrong & ~same_family[y, p] & same_group[y, p]
    cross_group = wrong & ~same_group[y, p]
    result = {
        "same_vendor": int(same_vendor.sum()),
        "same_group_different_vendor": int(same_group_other_vendor.sum()),
        "cross_group": int(cross_group.sum()),
        "all_errors": int(wrong.sum()),
    }
    if sum(result[key] for key in ("same_vendor", "same_group_different_vendor", "cross_group")) != result["all_errors"]:
        raise R12ContractError("three-tier error taxonomy does not sum to all errors")
    return result


def bidirectional_hard_flows(y_true: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(predicted, dtype=np.int64)
    if y.shape != p.shape:
        raise R12ContractError("hard-class flow arrays are not aligned")
    flows: dict[str, Any] = {}
    for panel, members in HARD_PANELS.items():
        counts: dict[str, int] = {}
        member_set = set(members)
        for true_label in members:
            for predicted_label in members:
                if true_label == predicted_label:
                    continue
                key = f"{true_label}->{predicted_label}"
                counts[key] = int(np.count_nonzero((y == true_label) & (p == predicted_label)))
        flows[panel] = {
            "members": sorted(member_set),
            "denominator": int(np.count_nonzero(np.isin(y, members))),
            "directed_flows": counts,
        }
    return flows


def _fold_net_hits(
    y: np.ndarray, prompts: np.ndarray, p_prob: np.ndarray, r_prob: np.ndarray, folds: np.ndarray
) -> dict[int, int]:
    p_pred, r_pred = predictions(p_prob), predictions(r_prob)
    return {
        int(fold): int(np.count_nonzero((p_pred[folds == fold] == y[folds == fold])) -
                       np.count_nonzero((r_pred[folds == fold] == y[folds == fold])))
        for fold in sorted(set(folds.tolist()))
    }


def decide_r12(
    *,
    valid: bool,
    nonconverged_fits: int,
    hits_p: int,
    hits_r: int,
    hits_d: int,
    seed_nets: Sequence[int],
    fold_nets: Mapping[int, int],
    delta_ll: float,
    ba_ci_low: float,
    source_ci_high: float | None = None,
) -> tuple[str, dict[str, bool]]:
    gates = {
        "valid_oof": bool(valid and nonconverged_fits == 0),
        "net_hits_ge_9": hits_p - hits_r >= 9,
        "both_seed_nets_positive": len(seed_nets) == 2 and all(value > 0 for value in seed_nets),
        "at_least_four_nonnegative_folds": sum(value >= 0 for value in fold_nets.values()) >= 4,
        "delta_ll_le_0_02": delta_ll <= 0.02,
        "paired_ba_ci_low_positive": ba_ci_low > 0.0,
        "p_hits_ge_d_hits": hits_p >= hits_d,
    }
    if not gates["valid_oof"]:
        return "INCOMPLETE_OR_INVALID", gates
    if hits_p <= hits_r or hits_p < hits_d:
        return "NO_GAIN", gates
    if source_ci_high is not None and source_ci_high < 0.0:
        return "NO_GAIN", gates
    if all(gates[name] for name in tuple(gates) if name != "valid_oof"):
        return ("RECOMMEND_FOLLOWUP" if source_ci_high is not None else "DEV_GAIN"), gates
    if hits_p > hits_r and ba_ci_low <= 0.0:
        return "INCONCLUSIVE", gates
    return "INCONCLUSIVE", gates


def evaluate_r12(
    *,
    row_ids: Sequence[int],
    prompt_ids: Sequence[str],
    fold_ids: Sequence[int],
    labels: Sequence[int],
    d_probabilities_by_seed: Mapping[int, np.ndarray],
    observer_probabilities: Mapping[str, np.ndarray],
    nonconverged_fits: int = 0,
    source_bootstrap_ci_high: float | None = None,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    prompts = np.asarray(list(map(str, prompt_ids)), dtype=str)
    folds = np.asarray(fold_ids, dtype=np.int64)
    ids = np.asarray(row_ids, dtype=np.int64)
    verify_oof_alignment(ids=ids, prompts=prompts, folds=folds, labels=y)
    if len(y) != 900:
        raise R12ContractError("primary R12 evaluation requires aligned 900-row Dev50 OOF")
    if len(set(prompts.tolist())) != 50 or any(np.count_nonzero(prompts == item) != 18 for item in set(prompts.tolist())):
        raise R12ContractError("Dev50 OOF must contain 18 rows per prompt")
    if set(map(int, d_probabilities_by_seed)) != {20261207, 20261208}:
        raise R12ContractError("both registered DeBERTa seeds are required")
    d = {seed: _validate_probabilities(value, name=f"D/{seed}") for seed, value in d_probabilities_by_seed.items()}
    if any(value.shape != (900, 18) for value in d.values()):
        raise R12ContractError("DeBERTa OOF probabilities have the wrong shape")
    m = {name: _validate_probabilities(value, name=f"M_{name}") for name, value in observer_probabilities.items()}
    if any(value.shape != (900, 18) for value in m.values()):
        raise R12ContractError("observer OOF probabilities have the wrong shape")
    fused = fuse_seeded_arms(d, m)
    metrics = {arm: row_metrics(value["mean"], y) for arm, value in fused.items()}
    predictions_by_arm = {arm: score["predicted"] for arm, score in metrics.items()}
    switch = switch_taxonomy(y, fused["R"]["mean"], fused["P"]["mean"])
    prompt_order, net_by_prompt = per_prompt_hit_deltas(y, prompts, predictions_by_arm["R"], predictions_by_arm["P"])
    draws, draw_hash = bootstrap_draws()
    bootstrap = paired_prompt_bootstrap(net_by_prompt, draws=draws)
    if draw_hash != EXPECTED_BOOTSTRAP_SHA256:
        raise R12ContractError("R12 bootstrap draw digest changed")
    seed_nets = []
    for seed in (20261207, 20261208):
        seed_p = predictions(fused["P"]["by_seed"][seed])
        seed_r = predictions(fused["R"]["by_seed"][seed])
        seed_nets.append(int(np.count_nonzero((seed_p == y)) - np.count_nonzero((seed_r == y))))
    fold_nets = _fold_net_hits(y, prompts, fused["P"]["mean"], fused["R"]["mean"], folds)
    best_prompt_index = int(np.argmax(net_by_prompt))
    best_prompt_net = int(net_by_prompt[best_prompt_index])
    leave_best_prompt_net = int(net_by_prompt.sum() - best_prompt_net)
    taxonomy = {arm: error_taxonomy(y, predictions_by_arm[arm]) for arm in metrics}
    hard_flows = {arm: bidirectional_hard_flows(y, predictions_by_arm[arm]) for arm in metrics}
    decision, gates = decide_r12(
        valid=True,
        nonconverged_fits=nonconverged_fits,
        hits_p=metrics["P"]["hits"],
        hits_r=metrics["R"]["hits"],
        hits_d=metrics["D"]["hits"],
        seed_nets=seed_nets,
        fold_nets=fold_nets,
        delta_ll=metrics["P"]["log_loss"] - metrics["R"]["log_loss"],
        ba_ci_low=bootstrap["ci_95"][0],
        source_ci_high=source_bootstrap_ci_high,
    )
    compact_metrics = {
        arm: {key: value for key, value in score.items() if key not in {"confusion", "predicted", "ranks"}}
        for arm, score in metrics.items()
    }
    mechanisms = {
        "temperature_projection_P_gt_C_by_hits": metrics["P"]["hits"] > metrics["C"]["hits"],
        "outer_product_alignment_P_gt_S_by_hits": metrics["P"]["hits"] > metrics["S"]["hits"],
        "interaction_P_gt_Z_by_hits": metrics["P"]["hits"] > metrics["Z"]["hits"],
    }
    return {
        "experiment_id": "NTL-R12",
        "scope_tag": "LOCAL_RESEARCH_ONLY",
        "submission_clearance": "NOT_SUBMISSION_CLEARED",
        "rows": len(y),
        "prompts": len(prompt_order),
        "metrics": compact_metrics,
        "switches_R_to_P": switch,
        "three_tier_error_taxonomy": taxonomy,
        "hard_class_bidirectional_flows": hard_flows,
        "paired_bootstrap_P_minus_R": bootstrap,
        "fold_net_hits_P_minus_R": {str(key): value for key, value in fold_nets.items()},
        "seed_net_hits_P_minus_R": seed_nets,
        "positive_prompt_count": int(np.count_nonzero(net_by_prompt > 0)),
        "leave_best_prompt_out_net_hits": leave_best_prompt_net,
        "gates": gates,
        "decision": decision,
        "nonconverged_fits": int(nonconverged_fits),
        "mechanism_claim_gates": mechanisms,
    }


def write_evaluation_report(path: str | Path, report: Mapping[str, Any]) -> str:
    """Write aggregate-only JSON; no prompt text or per-row predictions."""
    return safe_json_write(path, dict(report))


def load_numeric_oof_archive(path: str | Path, *, expected_rows: int = 900) -> dict[str, np.ndarray]:
    arrays = safe_numeric_npz_read(path)
    required = {"row_indices", "prompt_codes", "folds", "labels", "probabilities"}
    if set(arrays) != required:
        raise R12ContractError("OOF archive fields differ from the numeric alignment schema")
    n = expected_rows
    if arrays["row_indices"].shape != (n,) or arrays["prompt_codes"].shape != (n,) or arrays["folds"].shape != (n,) or arrays["labels"].shape != (n,) or arrays["probabilities"].shape != (n, 18):
        raise R12ContractError("OOF numeric archive has a wrong shape")
    if len(np.unique(arrays["row_indices"])) != n or np.any(arrays["labels"] < 0) or np.any(arrays["labels"] >= 18):
        raise R12ContractError("OOF numeric archive has invalid row alignment")
    _validate_probabilities(arrays["probabilities"], name="OOF archive probabilities")
    return arrays
