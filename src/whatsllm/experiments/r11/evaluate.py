"""FP64 R11 OOF evaluation, prompt-paired uncertainty and switch audits."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import logsumexp

from whatsllm.experiments.r11.contracts import (
    FOLDS,
    LABEL_GROUP,
    LABEL_TO_INDEX,
    N_LABELS,
    R11ContractError,
    assert_no_leakage,
    read_numeric_npz,
    validate_artifact_path,
    verify_oof_rows,
    write_json,
)
from whatsllm.schema import CANONICAL_LABELS

BOOTSTRAP_SEED = 20261207
BOOTSTRAP_DRAWS = 2000
EPSILON = 1e-12
REFERENCE_DRAW_SHA256 = "e55537e131209dcbb9afaa5983f1a8613c5b63abe3ce0e3320b493e0e87c28ec"


def _normalize_probabilities(value: np.ndarray, *, floor: float = EPSILON) -> np.ndarray:
    probabilities = np.asarray(value, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != N_LABELS or not np.isfinite(probabilities).all():
        raise ValueError("Evaluation probabilities must be finite n by 18 arrays")
    probabilities = np.maximum(probabilities, float(floor))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return probabilities


def softmax_logits(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != N_LABELS or not np.isfinite(values).all():
        raise ValueError("Logits must be finite n by 18 arrays")
    return _normalize_probabilities(np.exp(values - logsumexp(values, axis=1, keepdims=True)))


def fuse_p0_q(p0: np.ndarray, q: np.ndarray) -> np.ndarray:
    anchor = _normalize_probabilities(p0)
    candidate = _normalize_probabilities(q)
    if anchor.shape != candidate.shape:
        raise ValueError("Fusion inputs must align")
    return _normalize_probabilities(np.exp(0.9 * np.log(anchor) + 0.1 * np.log(candidate)))


def bootstrap_draws() -> tuple[np.ndarray, str]:
    draws = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED)).integers(
        0, 50, size=(BOOTSTRAP_DRAWS, 50), dtype=np.int64
    )
    digest = hashlib.sha256(draws.astype("<i8", copy=False).tobytes(order="C")).hexdigest()
    if digest != REFERENCE_DRAW_SHA256:
        raise R11ContractError("R11 prompt bootstrap draw hash differs from the registry pin")
    return draws, digest


def row_metrics(probabilities: np.ndarray, labels: Sequence[Any]) -> dict[str, Any]:
    p = _normalize_probabilities(probabilities)
    y = _labels_to_indices(labels)
    if len(p) != len(y):
        raise ValueError("Metric labels and probabilities do not align")
    prediction = np.argmax(p, axis=1)
    confusion = np.zeros((N_LABELS, N_LABELS), dtype=np.int64)
    np.add.at(confusion, (y, prediction), 1)
    support = confusion.sum(axis=1)
    recall = np.divide(np.diag(confusion), support, out=np.zeros(N_LABELS), where=support > 0)
    precision_den = confusion.sum(axis=0)
    precision = np.divide(np.diag(confusion), precision_den, out=np.zeros(N_LABELS), where=precision_den > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(N_LABELS), where=precision + recall > 0)
    ll = float(-np.log(p[np.arange(len(y)), y]).mean())
    groups = np.asarray([LABEL_GROUP[index] for index in y], dtype=object)
    conditional_losses = []
    for row, (truth, group) in enumerate(zip(y, groups)):
        classes = np.asarray([index for index, label_group in LABEL_GROUP.items() if label_group == group], dtype=np.int64)
        mass = float(p[row, classes].sum())
        conditional_losses.append(-np.log(max(p[row, truth], EPSILON) / max(mass, EPSILON)))
    return {
        "hits": int(np.sum(prediction == y)),
        "ba": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "ll": ll,
        "true_group_conditional_ll": float(np.mean(conditional_losses)),
        "predictions": prediction,
        "confusion": confusion,
        "recall": recall,
        "per_row_nll": -np.log(p[np.arange(len(y)), y]),
    }


def load_aligned_oof_logits(
    artifacts: Mapping[str, Mapping[int, str | Path | Mapping[int, str | Path]]],
    *,
    expected_ids: Sequence[Any],
    expected_prompt_ids: Sequence[Any],
    expected_folds: Sequence[int],
    expected_labels: Sequence[Any],
) -> dict[str, dict[int, np.ndarray]]:
    """Read safe numeric archives and reject any key, label or order mismatch."""
    ids = np.asarray([str(value) for value in expected_ids], dtype=str)
    prompts = np.asarray([str(value) for value in expected_prompt_ids], dtype=str)
    fold_raw = np.asarray(expected_folds)
    try:
        fold_numeric = fold_raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise R11ContractError("Expected OOF fold keys must be integer-valued") from exc
    if not np.isfinite(fold_numeric).all() or not np.equal(fold_numeric, np.floor(fold_numeric)).all():
        raise R11ContractError("Expected OOF fold keys must be finite integers")
    folds = fold_numeric.astype(np.int64)
    labels = np.asarray([str(value) for value in expected_labels], dtype=str)
    truth = __import__("pandas").DataFrame({"id": ids, "prompt_id": prompts, "fold": folds, "label": labels})
    verify_oof_rows(truth)
    output: dict[str, dict[int, np.ndarray]] = {}
    for arm, seed_paths in artifacts.items():
        if set(seed_paths) != {20261207, 20261208}:
            raise R11ContractError(f"{arm} must provide both seed archives")
        output[str(arm)] = {}
        for seed, path in seed_paths.items():
            if isinstance(path, Mapping):
                if set(int(value) for value in path) != set(FOLDS):
                    raise R11ContractError(f"{arm}/{seed} must provide all five fold archives")
                collected: dict[str, np.ndarray] = {}
                for fold, fold_path in path.items():
                    arrays = read_numeric_npz(fold_path)
                    if not {"ids", "prompts", "folds", "labels", "logits"}.issubset(arrays):
                        raise R11ContractError("Fold OOF archive lacks aligned keys or logits")
                    z = np.asarray(arrays["logits"], dtype=np.float64)
                    if z.shape != (180, N_LABELS) or not np.all(arrays["folds"] == int(fold)):
                        raise R11ContractError("Each fold archive must contain exactly its 180 held-out rows")
                    expected_lookup = {row_id: ix for ix, row_id in enumerate(ids.tolist())}
                    for row_ix, row_id in enumerate(arrays["ids"].astype(str).tolist()):
                        if row_id not in expected_lookup or row_id in collected:
                            raise R11ContractError("Fold OOF archive has an unknown or duplicate row ID")
                        expected_ix = expected_lookup[row_id]
                        if (str(arrays["prompts"][row_ix]) != prompts[expected_ix]
                                or int(arrays["folds"][row_ix]) != int(folds[expected_ix])
                                or str(arrays["labels"][row_ix]) != labels[expected_ix]):
                            raise R11ContractError("Fold OOF row prompt, label or fold differs from Dev")
                        collected[row_id] = z[row_ix]
                if set(collected) != set(ids.tolist()):
                    raise R11ContractError("Five fold archives do not cover every Dev row exactly once")
                logits = np.stack([collected[row_id] for row_id in ids.tolist()])
            else:
                arrays = read_numeric_npz(path)
                expected = {"ids": ids, "prompts": prompts, "folds": folds, "labels": labels}
                if any(key not in arrays or not np.array_equal(arrays[key], value) for key, value in expected.items()):
                    raise R11ContractError(f"{arm}/{seed} OOF archive keys or row order do not match Dev")
                logits = np.asarray(arrays.get("logits"), dtype=np.float64)
            if logits.shape != (len(ids), N_LABELS) or not np.isfinite(logits).all():
                raise R11ContractError(f"{arm}/{seed} OOF logits are incomplete or non-finite")
            output[str(arm)][int(seed)] = logits
    return output


def _labels_to_indices(labels: Sequence[Any]) -> np.ndarray:
    values: list[int] = []
    for label in labels:
        if isinstance(label, (int, np.integer)) and not isinstance(label, (bool, np.bool_)):
            index = int(label)
            if index < 0 or index >= N_LABELS:
                raise ValueError("Integer label is outside the canonical class range")
            values.append(index)
        else:
            try:
                values.append(LABEL_TO_INDEX[str(label)])
            except KeyError as exc:
                raise R11ContractError("Evaluation label is outside canonical order") from exc
    return np.asarray(values, dtype=np.int64)


def _prompt_summaries(prompt_ids: Sequence[Any], row_hits: np.ndarray, row_nll: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray]:
    prompts = np.asarray([str(value) for value in prompt_ids], dtype=object)
    ordered = sorted(set(prompts.tolist()))
    prompt_hits = np.asarray([int(np.sum(row_hits[prompts == prompt])) for prompt in ordered], dtype=np.int64)
    prompt_ll = np.asarray([float(np.mean(row_nll[prompts == prompt])) for prompt in ordered], dtype=np.float64)
    return ordered, prompt_hits, prompt_ll


def paired_bootstrap(
    left_prompt_hits: Sequence[int], right_prompt_hits: Sequence[int],
    left_prompt_ll: Sequence[float], right_prompt_ll: Sequence[float],
    *, draws: np.ndarray | None = None, draw_sha256: str | None = None,
) -> dict[str, Any]:
    left_h = np.asarray(left_prompt_hits, dtype=np.int64)
    right_h = np.asarray(right_prompt_hits, dtype=np.int64)
    left_l = np.asarray(left_prompt_ll, dtype=np.float64)
    right_l = np.asarray(right_prompt_ll, dtype=np.float64)
    if not (left_h.shape == right_h.shape == left_l.shape == right_l.shape == (50,)):
        raise ValueError("Prompt bootstrap requires exactly 50 aligned prompt summaries")
    if draws is None:
        draws, draw_sha256 = bootstrap_draws()
    delta_hits = left_h - right_h
    delta_ll = left_l - right_l
    boot_hits = delta_hits[draws].sum(axis=1)
    boot_ll = delta_ll[draws].mean(axis=1)
    return {
        "hits_delta": int(delta_hits.sum()),
        "ba_delta": float(delta_hits.sum() / 900.0),
        "ll_delta": float(delta_ll.mean()),
        "hit_delta_ci_95": [float(value) for value in np.quantile(boot_hits, [0.025, 0.975], method="linear")],
        "ba_delta_ci_95": [float(value / 900.0) for value in np.quantile(boot_hits, [0.025, 0.975], method="linear")],
        "ll_delta_ci_95": [float(value) for value in np.quantile(boot_ll, [0.025, 0.975], method="linear")],
        "bootstrap_wins": int(np.sum(boot_hits > 0)),
        "bootstrap_ties": int(np.sum(boot_hits == 0)),
        "bootstrap_losses": int(np.sum(boot_hits < 0)),
        "draw_sha256": draw_sha256,
        "draws": int(len(draws)),
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in columns})


def _switch_rows(
    comparison: str,
    probabilities: np.ndarray,
    anchor_probabilities: np.ndarray,
    labels: np.ndarray,
    prompt_ids: Sequence[Any],
) -> list[dict[str, Any]]:
    p = _normalize_probabilities(probabilities)
    p0 = _normalize_probabilities(anchor_probabilities)
    pred, base = p.argmax(axis=1), p0.argmax(axis=1)
    correct, base_correct = pred == labels, base == labels
    rescue = (~base_correct) & correct
    loss = base_correct & (~correct)
    wrong_to_wrong = (~base_correct) & (~correct) & (pred != base)
    unchanged = pred == base
    errors = ~correct
    same_vendor = np.zeros(len(labels), dtype=bool)
    from whatsllm.experiments.r11.contracts import LABEL_VENDOR
    same_group = np.zeros(len(labels), dtype=bool)
    for row in range(len(labels)):
        same_vendor[row] = LABEL_VENDOR[pred[row]] == LABEL_VENDOR[labels[row]]
        same_group[row] = LABEL_GROUP[pred[row]] == LABEL_GROUP[labels[row]]
    taxonomy = {
        "same_vendor": int(np.sum(errors & same_vendor)),
        "same_group_cross_vendor": int(np.sum(errors & ~same_vendor & same_group)),
        "cross_group": int(np.sum(errors & ~same_group)),
    }
    taxonomy_total = sum(taxonomy.values())
    # Directed paired confusions named in the registered §7 audit.
    directional_pairs = (
        ("GLM_to_Claude", "glm-5.3", "claude-opus-5"),
        ("Claude_to_GLM", "claude-opus-5", "glm-5.3"),
        ("GLM_5.3_to_GLM_flash", "glm-5.3", "glm-5.3-flash"),
        ("GLM_flash_to_GLM_5.3", "glm-5.3-flash", "glm-5.3"),
        ("Gemini_3.7_to_3.8", "gemini-3.7-flash", "gemini-3.8-flash"),
        ("Gemini_3.8_to_3.7", "gemini-3.8-flash", "gemini-3.7-flash"),
        ("Terra_to_Sol", "gpt-5.6-terra", "gpt-5.6-sol"),
        ("Sol_to_Terra", "gpt-5.6-sol", "gpt-5.6-terra"),
        ("Qwen_to_GPT55", "qwen3.8-max", "gpt-5.5"),
        ("GPT55_to_Qwen", "gpt-5.5", "qwen3.8-max"),
    )
    directional: dict[str, int] = {}
    for name, truth, guess in directional_pairs:
        directional[name] = int(np.sum((labels == LABEL_TO_INDEX[truth]) & (pred == LABEL_TO_INDEX[guess])))
    loss_delta = -np.log(_normalize_probabilities(p)[np.arange(len(labels)), labels])
    base_loss = -np.log(_normalize_probabilities(p0)[np.arange(len(labels)), labels])
    delta = loss_delta - base_loss
    switched = ~unchanged
    prompt_values = np.asarray([str(value) for value in prompt_ids], dtype=object)
    return [{
        "comparison": comparison,
        "rescue": int(rescue.sum()), "loss": int(loss.sum()),
        "wrong_to_different_wrong": int(wrong_to_wrong.sum()), "unchanged": int(unchanged.sum()),
        "net_hits": int(rescue.sum() - loss.sum()), "total_errors": int(errors.sum()),
        "taxonomy_same_vendor": taxonomy["same_vendor"],
        "taxonomy_same_group_cross_vendor": taxonomy["same_group_cross_vendor"],
        "taxonomy_cross_group": taxonomy["cross_group"],
        "taxonomy_sum_ok": taxonomy_total == int(errors.sum()),
        "ll_delta_changed_sum_over_900": float(delta[switched].sum() / 900.0),
        "ll_delta_unchanged_sum_over_900": float(delta[unchanged].sum() / 900.0),
        "prompt_count": int(len(set(prompt_values.tolist()))),
        **directional,
    }]


def evaluate_r11(
    *,
    ids: Sequence[Any], prompt_ids: Sequence[Any], folds: Sequence[int], labels: Sequence[Any],
    p0_probabilities: np.ndarray,
    seed_logits: Mapping[str, Mapping[int, np.ndarray]],
    output_dir: str | Path,
    project_root: str | Path | None = None,
    lengths: Sequence[float] | None = None,
    resource_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate aligned 900-row OOF logits; seeds are repeated measures, not rows."""
    ids_array = np.asarray([str(value) for value in ids], dtype=object)
    prompts = np.asarray([str(value) for value in prompt_ids], dtype=object)
    fold_raw = np.asarray(folds)
    try:
        fold_numeric = fold_raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise R11ContractError("Fold keys must be integer-valued") from exc
    if not np.isfinite(fold_numeric).all() or not np.equal(fold_numeric, np.floor(fold_numeric)).all():
        raise R11ContractError("Fold keys must be finite integers")
    fold_values = fold_numeric.astype(np.int64)
    y = _labels_to_indices(labels)
    n = len(ids_array)
    if n != 900 or len(set(ids_array.tolist())) != n or len(prompts) != n or len(fold_values) != n or len(y) != n:
        raise R11ContractError("R11 evaluator requires 900 unique aligned Dev rows")
    frame = __import__("pandas").DataFrame({"id": ids_array, "prompt_id": prompts, "fold": fold_values, "label": [CANONICAL_LABELS[i] for i in y]})
    verify_oof_rows(frame)
    if set(np.unique(fold_values)) != set(FOLDS):
        raise R11ContractError("OOF data must cover all five frozen folds")
    p0 = _normalize_probabilities(p0_probabilities)
    if p0.shape != (n, N_LABELS):
        raise ValueError("p0 must align to 900 OOF rows")
    if len(set(prompts.tolist())) != 50 or not np.all(np.unique(fold_values, return_counts=True)[1] == 180):
        raise R11ContractError("OOF requires 50 prompts and exactly 180 rows in each fold")
    draws, draw_hash = bootstrap_draws()
    output = Path(output_dir)
    # Artifact paths must remain within the R11 run/report root.
    artifact_root = Path(project_root).resolve() if project_root is not None else Path.cwd().resolve()
    relative = output.resolve().relative_to(artifact_root)
    validate_artifact_path(artifact_root, relative / "metrics.csv")
    if output.exists():
        raise R11ContractError("Evaluation output directory exists and will not be overwritten")
    output.mkdir(parents=True, exist_ok=False)

    predictions: dict[str, dict[str, Any]] = {}
    metric_rows: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []
    p0_score = row_metrics(p0, y)
    metric_rows.append({"arm": "p0", "seed": "baseline", "view": "anchor",
                        **{name: p0_score[name] for name in ("hits", "ba", "macro_f1", "ll", "true_group_conditional_ll")}})
    for fold in FOLDS:
        ix = np.flatnonzero(fold_values == fold)
        score = row_metrics(p0[ix], y[ix])
        fold_rows.append({"arm": "p0", "seed": "baseline", "view": "anchor", "fold": fold,
                          "rows": len(ix), "hits": score["hits"], "ba": score["ba"],
                          "macro_f1": score["macro_f1"], "ll": score["ll"]})
    for index, label in enumerate(CANONICAL_LABELS):
        class_rows.append({"arm": "p0", "seed": "baseline", "view": "anchor", "label": label,
                           "rows": int(np.sum(y == index)), "recall": p0_score["recall"][index]})
    for arm in sorted(seed_logits):
        seed_map = seed_logits[arm]
        if set(seed_map) != {20261207, 20261208}:
            raise R11ContractError(f"{arm} must include both registered seeds")
        logits_by_seed: dict[int, np.ndarray] = {}
        for seed in (20261207, 20261208):
            z = np.asarray(seed_map[seed], dtype=np.float64)
            if z.shape != (n, N_LABELS) or not np.isfinite(z).all():
                raise ValueError("Every core seed must provide exactly 900 finite 18-class logits")
            logits_by_seed[seed] = z
            q = softmax_logits(z)
            fused = fuse_p0_q(p0, q)
            for view, probability in (("standalone", q), ("p0_fusion", fused)):
                score = row_metrics(probability, y)
                key = f"{arm}:{seed}:{view}"
                predictions[key] = {"probabilities": probability, "score": score}
                metric_rows.append({"arm": arm, "seed": seed, "view": view,
                                    **{name: score[name] for name in ("hits", "ba", "macro_f1", "ll", "true_group_conditional_ll")}})
                for fold in FOLDS:
                    ix = np.flatnonzero(fold_values == fold)
                    fold_score = row_metrics(probability[ix], y[ix])
                    fold_rows.append({"arm": arm, "seed": seed, "view": view, "fold": fold,
                                      "rows": len(ix), "hits": fold_score["hits"], "ba": fold_score["ba"],
                                      "macro_f1": fold_score["macro_f1"], "ll": fold_score["ll"]})
                for index, label in enumerate(CANONICAL_LABELS):
                    class_rows.append({"arm": arm, "seed": seed, "view": view, "label": label,
                                       "rows": int(np.sum(y == index)), "recall": score["recall"][index]})
        mean_logits = (logits_by_seed[20261207] + logits_by_seed[20261208]) / 2.0
        pooled_q = softmax_logits(mean_logits)
        pooled_fused = fuse_p0_q(p0, pooled_q)
        for view, probability in (("two_seed_mean_logits", pooled_q), ("p0_fusion", pooled_fused)):
            key = f"{arm}:pooled:{view}"
            score = row_metrics(probability, y)
            predictions[key] = {"probabilities": probability, "score": score}
            metric_rows.append({"arm": arm, "seed": "pooled", "view": view,
                                **{name: score[name] for name in ("hits", "ba", "macro_f1", "ll", "true_group_conditional_ll")}})
            for fold in FOLDS:
                ix = np.flatnonzero(fold_values == fold)
                fold_score = row_metrics(probability[ix], y[ix])
                fold_rows.append({"arm": arm, "seed": "pooled", "view": view, "fold": fold,
                                  "rows": len(ix), "hits": fold_score["hits"], "ba": fold_score["ba"],
                                  "macro_f1": fold_score["macro_f1"], "ll": fold_score["ll"]})
            for index, label in enumerate(CANONICAL_LABELS):
                class_rows.append({"arm": arm, "seed": "pooled", "view": view, "label": label,
                                   "rows": int(np.sum(y == index)), "recall": score["recall"][index]})

    _write_csv(output / "metrics.csv", metric_rows,
               ("arm", "seed", "view", "hits", "ba", "macro_f1", "ll", "true_group_conditional_ll"))
    _write_csv(output / "per_fold.csv", fold_rows,
               ("arm", "seed", "view", "fold", "rows", "hits", "ba", "macro_f1", "ll"))
    _write_csv(output / "per_class.csv", class_rows,
               ("arm", "seed", "view", "label", "rows", "recall"))

    bootstrap_rows: list[dict[str, Any]] = []
    switch_rows: list[dict[str, Any]] = []
    anchor_score = p0_score
    anchor_prompts, anchor_hits, anchor_ll = _prompt_summaries(prompts, anchor_score["predictions"] == y, anchor_score["per_row_nll"])
    for arm in sorted(seed_logits):
        candidate = predictions[f"{arm}:pooled:p0_fusion"]
        score = candidate["score"]
        cand_prompts, cand_hits, cand_ll = _prompt_summaries(prompts, score["predictions"] == y, score["per_row_nll"])
        if cand_prompts != anchor_prompts:
            raise R11ContractError("Paired prompt order differs between p0 and candidate")
        bootstrap_rows.append({"contrast": f"{arm}+p0_vs_p0", **paired_bootstrap(cand_hits, anchor_hits, cand_ll, anchor_ll, draws=draws, draw_sha256=draw_hash)})
        switch_rows.extend(_switch_rows(f"{arm}+p0_vs_p0", candidate["probabilities"], p0, y, prompts))
    contrast_pairs = (("M", "L"), ("M", "X"), ("M", "FM"), ("M", "F"))
    for left, right in contrast_pairs:
        if left not in seed_logits or right not in seed_logits:
            continue
        left_score = predictions[f"{left}:pooled:two_seed_mean_logits"]["score"]
        right_score = predictions[f"{right}:pooled:two_seed_mean_logits"]["score"]
        left_pr, left_h, left_l = _prompt_summaries(prompts, left_score["predictions"] == y, left_score["per_row_nll"])
        right_pr, right_h, right_l = _prompt_summaries(prompts, right_score["predictions"] == y, right_score["per_row_nll"])
        bootstrap_rows.append({"contrast": f"{left}_vs_{right}", **paired_bootstrap(left_h, right_h, left_l, right_l, draws=draws, draw_sha256=draw_hash)})
        switch_rows.extend(_switch_rows(f"{left}_vs_{right}",
                                       predictions[f"{left}:pooled:two_seed_mean_logits"]["probabilities"],
                                       predictions[f"{right}:pooled:two_seed_mean_logits"]["probabilities"], y, prompts))
    # Difference-in-differences: (M-L)-(FM-F), paired by prompt.
    if all(arm in seed_logits for arm in ("M", "L", "FM", "F")):
        sums: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for arm in ("M", "L", "FM", "F"):
            score = predictions[f"{arm}:pooled:two_seed_mean_logits"]["score"]
            _, hit_count, ll_mean = _prompt_summaries(prompts, score["predictions"] == y, score["per_row_nll"])
            sums[arm] = (hit_count, ll_mean)
        interaction_hits = (sums["M"][0] - sums["L"][0]) - (sums["FM"][0] - sums["F"][0])
        interaction_ll = (sums["M"][1] - sums["L"][1]) - (sums["FM"][1] - sums["F"][1])
        bootstrap_rows.append({"contrast": "(M-L)-(FM-F)", **paired_bootstrap(interaction_hits, np.zeros(50, dtype=np.int64), interaction_ll, np.zeros(50), draws=draws, draw_sha256=draw_hash)})
    _write_csv(output / "paired_bootstrap.csv", bootstrap_rows,
               ("contrast", "hits_delta", "ba_delta", "ll_delta", "hit_delta_ci_95", "ba_delta_ci_95", "ll_delta_ci_95", "bootstrap_wins", "bootstrap_ties", "bootstrap_losses", "draw_sha256", "draws"))
    _write_csv(output / "switches.csv", switch_rows,
               ("comparison", "rescue", "loss", "wrong_to_different_wrong", "unchanged", "net_hits", "total_errors",
                "taxonomy_same_vendor", "taxonomy_same_group_cross_vendor", "taxonomy_cross_group", "taxonomy_sum_ok",
                "ll_delta_changed_sum_over_900", "ll_delta_unchanged_sum_over_900", "prompt_count",
                "GLM_to_Claude", "Claude_to_GLM", "GLM_5.3_to_GLM_flash", "GLM_flash_to_GLM_5.3",
                "Gemini_3.7_to_3.8", "Gemini_3.8_to_3.7", "Terra_to_Sol", "Sol_to_Terra", "Qwen_to_GPT55", "GPT55_to_Qwen"))

    pooled_confusions = {key: value["score"]["confusion"].tolist() for key, value in predictions.items() if ":pooled:" in key}
    write_json(output / "aggregate_confusion.json", {"label_order": list(CANONICAL_LABELS), "confusion": pooled_confusions})
    mechanism = {row["arm"] + ":" + str(row["seed"]) + ":" + row["view"]: row for row in metric_rows}
    write_json(output / "mechanism_ablation.json", {"metrics": mechanism, "contrasts": bootstrap_rows,
                                                       "switches": switch_rows, "bootstrap_draw_sha256": draw_hash})
    m_primary = predictions.get("M:pooled:p0_fusion")
    p0_metrics = row_metrics(p0, y)
    single_seed_fusions = [predictions.get(f"M:{seed}:p0_fusion") for seed in (20261207, 20261208)]
    practical = False
    candidates: dict[str, Any] = {"scope_tag": "LOCAL_RESEARCH_ONLY", "submission_clearance": "NOT_SUBMISSION_CLEARED"}
    if m_primary is not None:
        per_fold_hit_delta = []
        m_probs = m_primary["probabilities"]
        for fold in FOLDS:
            ix = np.flatnonzero(fold_values == fold)
            per_fold_hit_delta.append(int(np.sum(m_probs[ix].argmax(axis=1) == y[ix]) - np.sum(p0[ix].argmax(axis=1) == y[ix])))
        m_ll_delta = m_primary["score"]["ll"] - p0_metrics["ll"]
        seed_gain = [item["score"]["hits"] - p0_metrics["hits"] for item in single_seed_fusions if item is not None]
        practical = (m_primary["score"]["hits"] >= 420 and m_ll_delta <= 0.02 and
                     sum(delta >= 0 for delta in per_fold_hit_delta) >= 4 and
                     len(seed_gain) == 2 and all(delta > 0 for delta in seed_gain))
        m_bootstrap = next((row for row in bootstrap_rows if row["contrast"] == "M+p0_vs_p0"), None)
        complete_core = all(arm in seed_logits for arm in ("L", "M", "X", "F", "FM"))
        independent_replay = bool((resource_metadata or {}).get("independent_replay_passed", False))
        strong = bool(practical and m_primary["score"]["hits"] >= 423 and m_bootstrap and
                      m_bootstrap["ba_delta_ci_95"][0] > 0 and complete_core and independent_replay)
        candidates["M_plus_p0"] = {"hits": m_primary["score"]["hits"], "p0_hits": p0_metrics["hits"],
            "ll_delta": m_ll_delta, "single_seed_hit_delta": seed_gain,
            "fold_hit_delta": per_fold_hit_delta,
            "practical_gate": bool(practical), "strong_gate": bool(strong),
            "status": "PRACTICAL_CANDIDATE" if practical else "NO_GO_OR_INCOMPLETE"}
        standalone_m = predictions.get("M:pooled:two_seed_mean_logits")
        fm_standalone = predictions.get("FM:pooled:two_seed_mean_logits")
        standalone_m_seed_hits = [predictions.get(f"M:{seed}:standalone", {}).get("score", {}).get("hits") for seed in (20261207, 20261208)]
        fm_seed_hits = [predictions.get(f"FM:{seed}:standalone", {}).get("score", {}).get("hits") for seed in (20261207, 20261208)]
        representation = bool(standalone_m and fm_standalone and
            standalone_m["score"]["hits"] >= fm_standalone["score"]["hits"] + 10 and
            standalone_m["score"]["true_group_conditional_ll"] < fm_standalone["score"]["true_group_conditional_ll"] and
            all(mh is not None and fh is not None and mh > fh for mh, fh in zip(standalone_m_seed_hits, fm_seed_hits)))
        candidates["representation_contribution"] = {
            "status": "PASS" if representation else "NOT_ESTABLISHED",
            "M_minus_FM_hits": (standalone_m["score"]["hits"] - fm_standalone["score"]["hits"]) if standalone_m and fm_standalone else None,
            "M_conditional_ll": standalone_m["score"]["true_group_conditional_ll"] if standalone_m else None,
            "FM_conditional_ll": fm_standalone["score"]["true_group_conditional_ll"] if fm_standalone else None,
            "M_seed_hits": standalone_m_seed_hits, "FM_seed_hits": fm_seed_hits,
        }
        l_standalone = predictions.get("L:pooled:two_seed_mean_logits")
        f_standalone = predictions.get("F:pooled:two_seed_mean_logits")
        candidates["general_finetuning_L_minus_F"] = {
            "hit_delta": (l_standalone["score"]["hits"] - f_standalone["score"]["hits"]) if l_standalone and f_standalone else None,
            "ll_delta": (l_standalone["score"]["ll"] - f_standalone["score"]["ll"]) if l_standalone and f_standalone else None,
        }
        m_standalone = predictions.get("M:pooled:two_seed_mean_logits")
        matching = {}
        for control in ("L", "X"):
            value = predictions.get(f"{control}:pooled:two_seed_mean_logits")
            seed_deltas = []
            fusion_delta = None
            if value and m_standalone:
                for seed in (20261207, 20261208):
                    m_one = predictions.get(f"M:{seed}:standalone")
                    c_one = predictions.get(f"{control}:{seed}:standalone")
                    if m_one and c_one:
                        seed_deltas.append(int(m_one["score"]["hits"] - c_one["score"]["hits"]))
                fusion_delta = int(m_primary["score"]["hits"] - predictions[f"{control}:pooled:p0_fusion"]["score"]["hits"]) if f"{control}:pooled:p0_fusion" in predictions else None
            bootstrap_contrast = next((row for row in bootstrap_rows if row["contrast"] == f"M_vs_{control}"), None)
            interval_lower = bootstrap_contrast["ba_delta_ci_95"][0] if bootstrap_contrast else None
            passed = bool(seed_deltas and all(delta > 0 for delta in seed_deltas) and fusion_delta is not None and fusion_delta > 0)
            matching[control] = {"seed_standalone_hit_deltas": seed_deltas, "M_plus_p0_hit_delta": fusion_delta,
                                 "paired_ba_ci_lower": interval_lower, "pass": passed,
                                 "evidence": "INSUFFICIENT_INTERVAL_TOUCHES_ZERO" if passed and interval_lower is not None and interval_lower <= 0 else ("DIRECTIONAL_PASS" if passed else "NOT_ESTABLISHED")}
        candidates["matching_mechanism"] = matching
    if lengths is not None:
        length_values = np.asarray(lengths, dtype=np.float64)
        if length_values.shape != (n,):
            raise ValueError("Length diagnostics must align with OOF rows")
        length_diagnostics: list[dict[str, Any]] = []
        for arm in sorted(seed_logits):
            probability = predictions[f"{arm}:pooled:two_seed_mean_logits"]["probabilities"]
            prediction = probability.argmax(axis=1)
            for fold in FOLDS:
                train_lengths = length_values[fold_values != fold]
                held_ix = np.flatnonzero(fold_values == fold)
                edges = np.quantile(train_lengths, [0.25, 0.5, 0.75])
                bins = np.digitize(length_values[held_ix], edges, right=True)
                for bucket in range(4):
                    selected = held_ix[bins == bucket]
                    if len(selected):
                        length_diagnostics.append({"arm": arm, "fold": fold, "train_quartile": bucket + 1,
                            "rows": len(selected), "hits": int(np.sum(prediction[selected] == y[selected])),
                            "ba": float(np.mean(prediction[selected] == y[selected]))})
        write_json(output / "length_diagnostics.json", {"rows": length_diagnostics,
            "interpretation": "fold-specific train-quantile bins; analysis only"})
    write_json(output / "CANDIDATES.json", candidates)
    resources = dict(resource_metadata or {})
    resources.setdefault("new_model_load_seconds", "unknown")
    resources.setdefault("system_load_seconds_including_p0", "unknown")
    resources.setdefault("peak_vram_mib", "unknown")
    resources.setdefault("single_passage_equivalent_seconds", "unknown")
    resources.setdefault("offline_budget_estimate", "unknown; no Kaggle measurement implied")
    report = {"rows": n, "prompts": int(len(set(prompts.tolist())),), "folds": 5,
              "bootstrap_draw_sha256": draw_hash, "anchor_p0": {key: anchor_score[key] for key in ("hits", "ba", "macro_f1", "ll", "true_group_conditional_ll")},
              "metric_rows": len(metric_rows), "resource_metadata": resources,
              "scope_tag": "LOCAL_RESEARCH_ONLY", "submission_clearance": "NOT_SUBMISSION_CLEARED"}
    write_json(output / "report.json", report)
    return {"report": report, "candidates": candidates, "bootstrap": bootstrap_rows}
