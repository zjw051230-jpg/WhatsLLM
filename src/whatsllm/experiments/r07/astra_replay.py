"""ID-joined, read-only replay of the NTL-R07 Astra-1 C2 blend."""

from __future__ import annotations

import argparse
import json
import pathlib
from collections import Counter
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.common import (
    FAMILY_MAP,
    LABELS,
    NUM_CLASSES,
    evaluate_oof_probabilities,
    logpool_probs,
    normalize_probs,
    paired_prompt_cluster_bootstrap,
    scope_metadata,
    sha256_file,
    verify_r06_split_and_load_datasets,
)


STATES: tuple[str, ...] = ("correct", "within_family_err", "cross_family_err")
DEFAULT_C2_DIR = pathlib.Path("runs/NTL-R07/C/C2_patch_multiprototype_shrinkage")
DEFAULT_OUTPUT = pathlib.Path("research/NTL-R07/astra0_c2_replay.json")
BASELINE_SUMMARY = pathlib.Path("research/NTL-R06A/artifacts/unified_blend_summary.json")
MANIFEST_NAMES = (
    "artifact_manifest.json",
    "oof_manifest.json",
    "aggregate_manifest.json",
    "manifest.json",
)


def verify_expected_sha256(path: pathlib.Path, expected_sha256: str, *, description: str) -> str:
    """Hash one explicitly selected artifact and raise on a manifest mismatch."""
    path = pathlib.Path(path)
    if not path.is_file():
        raise ValueError(f"Missing {description}: {path}")
    actual = sha256_file(path)
    expected = str(expected_sha256).lower()
    if actual.lower() != expected:
        raise ValueError(f"SHA-256 mismatch for {description}: {actual} != {expected}")
    return actual


def _digest_entries(manifest: Mapping[str, Any]) -> list[tuple[str | None, str]]:
    """Collect path/digest pairs from common JSON artifact-manifest layouts."""
    digest_keys = ("sha256", "file_sha256", "sha_256", "digest")
    path_keys = ("path", "file", "filename", "relative_path", "artifact")
    entries: list[tuple[str | None, str]] = []

    def walk(value: Any, path_hint: str | None = None) -> None:
        if isinstance(value, Mapping):
            digest = next((value[k] for k in digest_keys if k in value), None)
            recorded_path = next((value[k] for k in path_keys if k in value), path_hint)
            if digest is not None:
                entries.append((str(recorded_path) if recorded_path is not None else None, str(digest)))
            for key, child in value.items():
                if isinstance(child, (Mapping, list, tuple)):
                    walk(child, str(key))
        elif isinstance(value, (list, tuple)):
            for child in value:
                walk(child, path_hint)

    walk(manifest)
    return entries


def verify_manifest_sha256(
    data_path: pathlib.Path,
    manifest: Mapping[str, Any],
    *,
    required: bool = True,
) -> str | None:
    """Verify the manifest digest for ``data_path``; return None if optional and absent."""
    data_path = pathlib.Path(data_path)
    matches = [
        digest
        for recorded_path, digest in _digest_entries(manifest)
        if recorded_path is not None and pathlib.Path(recorded_path).name == data_path.name
    ]
    if not matches:
        if required:
            raise ValueError(f"Manifest has no SHA-256 entry for {data_path.name}")
        return None
    if len(set(d.lower() for d in matches)) != 1:
        raise ValueError(f"Manifest has conflicting SHA-256 entries for {data_path.name}")
    return verify_expected_sha256(data_path, matches[0], description=f"manifest artifact {data_path.name}")


def _manifest_candidates(data_path: pathlib.Path) -> list[pathlib.Path]:
    return [data_path.parent / name for name in MANIFEST_NAMES if (data_path.parent / name).is_file()]


def _verify_optional_adjacent_manifests(data_path: pathlib.Path) -> list[dict[str, Any]]:
    checked: list[dict[str, Any]] = []
    for manifest_path in _manifest_candidates(data_path):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest = verify_manifest_sha256(data_path, manifest, required=False)
        if digest is not None:
            checked.append({"manifest": str(manifest_path), "sha256": digest})
    return checked


def _id_column(frame: pd.DataFrame, source_name: str) -> pd.Series:
    if "id" not in frame.columns:
        raise ValueError(f"{source_name} has no id column")
    ids = frame["id"]
    if ids.isna().any():
        raise ValueError(f"{source_name} contains null IDs")
    return ids.astype(str)


def _fold_columns(frame: pd.DataFrame, source_name: str) -> list[str]:
    columns = [column for column in ("fold", "r06_dev_fold", "dev_fold") if column in frame.columns]
    if columns:
        return columns
    raise ValueError(f"{source_name} has no fold column")


def align_oof_by_id(dev: pd.DataFrame, oof: pd.DataFrame, *, source_name: str = "OOF") -> pd.DataFrame:
    """Return OOF rows in Dev order using a validated one-to-one ID join."""
    if "model" not in dev.columns or "model" not in oof.columns:
        raise ValueError(f"{source_name} is missing the required model label")
    dev_fold_cols = _fold_columns(dev, "Dev")
    oof_fold_cols = _fold_columns(oof, source_name)

    dev_ids = _id_column(dev, "Dev")
    oof_ids = _id_column(oof, source_name)
    if dev_ids.duplicated().any():
        raise ValueError("Dev contains duplicate IDs")
    if oof_ids.duplicated().any():
        raise ValueError(f"{source_name} contains duplicate IDs")
    dev_set, oof_set = set(dev_ids), set(oof_ids)
    missing = dev_set - oof_set
    extra = oof_set - dev_set
    if missing or extra:
        raise ValueError(
            f"{source_name} ID mismatch: missing={len(missing)}, extra={len(extra)}"
        )

    dev_fold_values = pd.to_numeric(dev[dev_fold_cols[0]], errors="raise").to_numpy()
    for column in dev_fold_cols[1:]:
        values = pd.to_numeric(dev[column], errors="raise").to_numpy()
        if not np.array_equal(dev_fold_values, values):
            raise ValueError(f"Dev fold columns disagree: {dev_fold_cols}")
    left = pd.DataFrame(
        {
            "id": dev_ids.to_numpy(),
            "_dev_order": np.arange(len(dev), dtype=np.int64),
            "_dev_fold": dev_fold_values,
            "_dev_model": dev["model"].astype(str).to_numpy(),
        }
    )
    right = oof.copy()
    right["id"] = oof_ids.to_numpy()
    for index, column in enumerate(oof_fold_cols):
        right[f"_oof_fold_{index}"] = pd.to_numeric(right[column], errors="raise").to_numpy()
    right["_oof_model"] = right["model"].astype(str).to_numpy()
    joined = left.merge(right, on="id", how="left", sort=False, validate="one_to_one", indicator=True)
    if not (joined["_merge"] == "both").all():
        raise ValueError(f"{source_name} failed its one-to-one ID join")
    joined = joined.sort_values("_dev_order", kind="stable").reset_index(drop=True)
    for index, column in enumerate(oof_fold_cols):
        if not np.array_equal(joined["_dev_fold"].to_numpy(), joined[f"_oof_fold_{index}"].to_numpy()):
            raise ValueError(f"{source_name} fold mismatch against Dev in {column}")
    if not np.array_equal(joined["_dev_model"].to_numpy(), joined["_oof_model"].to_numpy()):
        raise ValueError(f"{source_name} model label mismatch against Dev")
    temp_columns = [f"_oof_fold_{index}" for index in range(len(oof_fold_cols))]
    return joined.drop(columns=["_dev_order", "_dev_fold", "_dev_model", *temp_columns, "_oof_model", "_merge"])


def probability_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Extract a canonical-order FP64 probability matrix from an OOF table."""
    if all(f"prob_{label}" in frame.columns for label in LABELS):
        columns = [f"prob_{label}" for label in LABELS]
    elif all(label in frame.columns for label in LABELS):
        columns = list(LABELS)
    elif all(f"prob_{i:02d}" in frame.columns for i in range(NUM_CLASSES)):
        columns = [f"prob_{i:02d}" for i in range(NUM_CLASSES)]
    elif all(f"prob_{i}" in frame.columns for i in range(NUM_CLASSES)):
        columns = [f"prob_{i}" for i in range(NUM_CLASSES)]
    else:
        raise ValueError("OOF probability columns do not match the canonical 18-class schema")
    try:
        return normalize_probs(frame[columns].to_numpy(dtype=np.float64))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid probability columns: {exc}") from exc


def _load_baseline_groups(root: pathlib.Path, dev: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    summary_path = root / BASELINE_SUMMARY
    if not summary_path.is_file():
        raise ValueError(f"Missing 7-group source manifest: {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    groups = summary.get("groups")
    sources = summary.get("oof_sources")
    if not isinstance(groups, Mapping) or len(groups) != 7 or not isinstance(sources, Mapping):
        raise ValueError("7-group manifest must define exactly seven groups and OOF sources")

    group_probs: dict[str, np.ndarray] = {}
    source_audit: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for group_name in sorted(groups):
        member_probs: list[np.ndarray] = []
        for source_name in groups[group_name]:
            if source_name in seen_sources:
                raise ValueError(f"Baseline source occurs in multiple groups: {source_name}")
            seen_sources.add(source_name)
            if source_name not in sources:
                raise ValueError(f"Missing source entry for {source_name}")
            info = sources[source_name]
            relative_path = info.get("relative_path")
            expected_sha = info.get("file_sha256")
            if not relative_path or not expected_sha:
                raise ValueError(f"Incomplete source digest metadata for {source_name}")
            source_path = root / pathlib.Path(relative_path)
            actual_sha = verify_expected_sha256(
                source_path, expected_sha, description=f"7-group OOF {source_name}"
            )
            adjacent = _verify_optional_adjacent_manifests(source_path)
            oof = pd.read_parquet(source_path)
            joined = align_oof_by_id(dev, oof, source_name=source_name)
            member_probs.append(probability_matrix(joined))
            source_audit.append(
                {
                    "source": source_name,
                    "path": str(pathlib.Path(relative_path)),
                    "sha256": actual_sha,
                    "adjacent_manifests_verified": adjacent,
                }
            )
        if not member_probs:
            raise ValueError(f"Empty baseline group: {group_name}")
        group_probs[str(group_name)] = logpool_probs(member_probs)
    if len(seen_sources) != len(sources):
        ungrouped = sorted(set(sources) - seen_sources)
        raise ValueError(f"Ungrouped source(s) in 7-group manifest: {ungrouped}")
    return group_probs, source_audit


def _load_c2(root: pathlib.Path, c2_dir: pathlib.Path, dev: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    c2_dir = c2_dir if c2_dir.is_absolute() else root / c2_dir
    oof_path = c2_dir / "oof.parquet"
    manifest_path = c2_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing required C2 artifact manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_sha = verify_manifest_sha256(oof_path, manifest, required=True)
    expected_split = manifest.get("r06_split_sha256")
    if expected_split is not None and expected_split != scope_metadata()["r06_split_sha256"]:
        raise ValueError("C2 artifact manifest has a different R06 split SHA")
    oof = pd.read_parquet(oof_path)
    joined = align_oof_by_id(dev, oof, source_name="C2")
    probs = probability_matrix(joined)
    return probs, {
        "path": str(c2_dir / "oof.parquet"),
        "manifest": str(manifest_path),
        "sha256": actual_sha,
    }


def _states(y_idx: np.ndarray, pred_idx: np.ndarray) -> np.ndarray:
    result = np.empty(len(y_idx), dtype=object)
    for i, (actual, predicted) in enumerate(zip(y_idx, pred_idx)):
        if actual == predicted:
            result[i] = "correct"
        elif FAMILY_MAP[LABELS[int(actual)]] == FAMILY_MAP[LABELS[int(predicted)]]:
            result[i] = "within_family_err"
        else:
            result[i] = "cross_family_err"
    return result


def _confusion(y_idx: np.ndarray, pred_idx: np.ndarray) -> np.ndarray:
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(matrix, (y_idx, pred_idx), 1)
    return matrix


def _delta_summary(delta: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    values = delta[mask]
    return {
        "n": int(len(values)),
        "sum": float(values.sum(dtype=np.float64)),
        "mean": float(values.mean(dtype=np.float64)) if len(values) else 0.0,
    }


def _family_hits(y_idx: np.ndarray, pred_idx: np.ndarray) -> int:
    return int(
        sum(
            FAMILY_MAP[LABELS[int(actual)]] == FAMILY_MAP[LABELS[int(predicted)]]
            for actual, predicted in zip(y_idx, pred_idx)
        )
    )


def _pair_count(y_idx: np.ndarray, pred_idx: np.ndarray, true_labels: set[str], pred_labels: set[str]) -> int:
    labels = np.asarray(LABELS, dtype=object)
    true_mask = np.isin(labels[y_idx], list(true_labels))
    pred_mask = np.isin(labels[pred_idx], list(pred_labels))
    return int(np.sum(true_mask & pred_mask))


def _audit_pair_counts(y_idx: np.ndarray, pred7: np.ndarray, pred8: np.ndarray) -> dict[str, Any]:
    label_set = set(LABELS)
    claude = {label for label in LABELS if FAMILY_MAP[label] == "anthropic"}
    glm = {label for label in LABELS if FAMILY_MAP[label] == "zai"}
    openai = {label for label in LABELS if FAMILY_MAP[label] == "openai"}
    kimi = {"kimi-k3"} & label_set
    required = {
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-5.6-luna",
        "claude-opus-4-8",
        "claude-opus-4-6",
    }
    if not kimi or not required.issubset(label_set):
        raise ValueError("Canonical labels are missing one or more required R07 audit classes")
    definitions = {
        "glm_to_claude": (glm, claude),
        "claude_to_glm": (claude, glm),
        "kimi_to_openai": (kimi, openai),
        "kimi_to_claude": (kimi, claude),
        "gemini_3_8_to_3_7": ({"gemini-3.8-flash"}, {"gemini-3.7-flash"}),
        "gemini_3_7_to_3_8": ({"gemini-3.7-flash"}, {"gemini-3.8-flash"}),
        "gpt_sol_to_luna": ({"gpt-5.6-sol"}, {"gpt-5.6-luna"}),
        "gpt_terra_to_luna": ({"gpt-5.6-terra"}, {"gpt-5.6-luna"}),
        "claude_opus_4_8_to_4_6": ({"claude-opus-4-8"}, {"claude-opus-4-6"}),
    }
    result: dict[str, Any] = {}
    for name, (true_labels, pred_labels) in definitions.items():
        count7 = _pair_count(y_idx, pred7, true_labels, pred_labels)
        count8 = _pair_count(y_idx, pred8, true_labels, pred_labels)
        result[name] = {"7g": count7, "B8": count8, "delta_B8_minus_7g": count8 - count7}
    result["gemini_3_8_3_7_bidirectional_total"] = {
        key: result["gemini_3_8_to_3_7"][key] + result["gemini_3_7_to_3_8"][key]
        for key in ("7g", "B8", "delta_B8_minus_7g")
    }
    result["gpt_sol_terra_to_luna_total"] = {
        key: result["gpt_sol_to_luna"][key] + result["gpt_terra_to_luna"][key]
        for key in ("7g", "B8", "delta_B8_minus_7g")
    }
    return result


def _top_off_diagonal_pair_deltas(delta_matrix: np.ndarray, n: int = 10) -> dict[str, Any]:
    rows, cols = np.where((delta_matrix != 0) & (~np.eye(NUM_CLASSES, dtype=bool)))
    entries = [
        {"true": LABELS[int(i)], "pred": LABELS[int(j)], "delta_count": int(delta_matrix[i, j])}
        for i, j in zip(rows, cols)
    ]
    positives = sorted((item for item in entries if item["delta_count"] > 0), key=lambda x: (-x["delta_count"], x["true"], x["pred"]))
    negatives = sorted((item for item in entries if item["delta_count"] < 0), key=lambda x: (x["delta_count"], x["true"], x["pred"]))
    return {"positive": positives[:n], "negative": negatives[:n]}


def _assert_w1_metrics(metrics7: Mapping[str, Any], metrics8: Mapping[str, Any]) -> None:
    targets = {
        "7g": (metrics7, {"exact_hits": 371, "balanced_accuracy_18": 371 / 900, "macro_f1": 0.398404, "multi_class_log_loss": 1.761810}),
        "B8": (metrics8, {"exact_hits": 384, "balanced_accuracy_18": 384 / 900, "macro_f1": 0.415488, "multi_class_log_loss": 1.797506}),
    }
    for name, (actual, expected) in targets.items():
        for key, target in expected.items():
            value = actual[key]
            if isinstance(target, int):
                if int(value) != target:
                    raise ValueError(f"W1 metric mismatch for {name} {key}: {value} != {target}")
            elif not np.isclose(float(value), target, atol=1e-6, rtol=0.0):
                raise ValueError(f"W1 metric mismatch for {name} {key}: {value} != {target}")


def analyze_replay(
    dev: pd.DataFrame,
    p7: np.ndarray,
    p8: np.ndarray,
    *,
    include_prompt_analyses: bool = True,
    assert_w1: bool = False,
) -> dict[str, Any]:
    """Compute paired states, metrics, confusion, ΔLL and prompt/fold summaries."""
    if "model" not in dev.columns:
        raise ValueError("Dev has no model labels")
    p7 = normalize_probs(p7)
    p8 = normalize_probs(p8)
    if len(dev) != len(p7) or len(dev) != len(p8):
        raise ValueError("Dev and probability row counts differ")
    if dev["id"].astype(str).duplicated().any():
        raise ValueError("Dev contains duplicate IDs")
    y_idx = np.asarray([LABELS.index(str(label)) for label in dev["model"]], dtype=np.int64)
    pred7 = p7.argmax(axis=1)
    pred8 = p8.argmax(axis=1)
    state7, state8 = _states(y_idx, pred7), _states(y_idx, pred8)

    metrics7 = evaluate_oof_probabilities(dev, p7, name="7g")
    metrics8 = evaluate_oof_probabilities(dev, p8, name="B8")
    if assert_w1:
        if len(dev) != 900 or dev["id"].astype(str).nunique() != 900:
            raise ValueError(f"Expected exactly 900 unique Dev IDs, found {len(dev)} rows")
        _assert_w1_metrics(metrics7, metrics8)

    state_counts = {
        "7g": {state: int(np.sum(state7 == state)) for state in STATES},
        "B8": {state: int(np.sum(state8 == state)) for state in STATES},
    }
    transition = np.zeros((3, 3), dtype=np.int64)
    state_index = {state: index for index, state in enumerate(STATES)}
    for from_state, to_state in zip(state7, state8):
        transition[state_index[str(from_state)], state_index[str(to_state)]] += 1
    row_marginals = transition.sum(axis=1)
    column_marginals = transition.sum(axis=0)
    rescued = int(np.sum((state7 != "correct") & (state8 == "correct")))
    spoiled = int(np.sum((state7 == "correct") & (state8 != "correct")))

    family_hits7, family_hits8 = _family_hits(y_idx, pred7), _family_hits(y_idx, pred8)
    within7 = family_hits7 - int(np.sum(pred7 == y_idx))
    cross7 = len(dev) - family_hits7
    within8 = family_hits8 - int(np.sum(pred8 == y_idx))
    cross8 = len(dev) - family_hits8
    if within8 + cross8 != len(dev) - int(np.sum(pred8 == y_idx)):
        raise ValueError("B8 within-family and cross-family errors do not conserve wrong predictions")
    if int(transition.sum()) != len(dev):
        raise ValueError("Paired transition matrix does not conserve rows")
    if rescued - spoiled != int(np.sum(pred8 == y_idx) - np.sum(pred7 == y_idx)):
        raise ValueError("Rescued minus spoiled hits does not equal the net hit delta")
    if assert_w1 and (within8 + cross8 != 516 or rescued - spoiled != 13):
        raise ValueError("B8 family errors or rescued/spoiled conservation failed the W1 contract")

    confusion7, confusion8 = _confusion(y_idx, pred7), _confusion(y_idx, pred8)
    confusion_delta = confusion8 - confusion7

    row_index = np.arange(len(dev))
    nll7 = -np.log(p7[row_index, y_idx])
    nll8 = -np.log(p8[row_index, y_idx])
    delta_ll = nll8 - nll7
    top2 = np.partition(p7, -2, axis=1)[:, -2:]
    margin = np.max(top2, axis=1) - np.min(top2, axis=1)
    winner_bucket = np.full(len(dev), "changed_wrong_to_wrong", dtype=object)
    same_winner = pred7 == pred8
    correct7, correct8 = pred7 == y_idx, pred8 == y_idx
    winner_bucket[same_winner & correct7 & correct8] = "unchanged_correct"
    winner_bucket[same_winner & ~correct7 & ~correct8] = "unchanged_wrong"
    winner_bucket[~correct7 & correct8] = "rescued_to_correct"
    winner_bucket[correct7 & ~correct8] = "spoiled_from_correct"
    winner_order = (
        "unchanged_correct",
        "unchanged_wrong",
        "rescued_to_correct",
        "spoiled_from_correct",
        "changed_wrong_to_wrong",
    )
    by_winner = {
        bucket: _delta_summary(delta_ll, winner_bucket == bucket)
        for bucket in winner_order
    }

    # Stable equal-count quartiles avoid qcut's variable bins when margins tie.
    sorted_rows = np.argsort(margin, kind="stable")
    quartile_bins = np.array_split(sorted_rows, 4)
    by_margin: dict[str, Any] = {}
    for quartile, rows in enumerate(quartile_bins, start=1):
        mask = np.zeros(len(dev), dtype=bool)
        mask[rows] = True
        summary = _delta_summary(delta_ll, mask)
        summary["margin_min"] = float(np.min(margin[mask])) if mask.any() else None
        summary["margin_max"] = float(np.max(margin[mask])) if mask.any() else None
        by_margin[f"Q{quartile}"] = summary

    true_families = np.asarray([FAMILY_MAP[str(label)] for label in dev["model"]], dtype=object)
    by_family = {
        family: _delta_summary(delta_ll, true_families == family)
        for family in sorted(set(true_families.tolist()))
    }
    by_class: dict[str, Any] = {}
    for class_idx, label in enumerate(LABELS):
        class_mask = y_idx == class_idx
        by_class[label] = {
            **_delta_summary(delta_ll, class_mask),
            "per_class_recall_7g": float(correct7[class_mask].mean()) if class_mask.any() else 0.0,
            "per_class_recall_B8": float(correct8[class_mask].mean()) if class_mask.any() else 0.0,
            "net_hit_delta_B8_minus_7g": int(np.sum(correct8[class_mask]) - np.sum(correct7[class_mask])),
        }

    total_delta_sum = float(delta_ll.sum(dtype=np.float64))
    decomposition_sums = {
        "winner_status": float(sum(v["sum"] for v in by_winner.values())),
        "margin_quartile": float(sum(v["sum"] for v in by_margin.values())),
        "true_family": float(sum(v["sum"] for v in by_family.values())),
        "true_class": float(sum(v["sum"] for v in by_class.values())),
    }
    if any(not np.isclose(value, total_delta_sum, atol=1e-12, rtol=0.0) for value in decomposition_sums.values()):
        raise ValueError("ΔLL strata do not exactly decompose the total within FP64 tolerance")

    delta_ll_report = {
        "definition": "nll(B8) - nll(7g), with canonical-class probabilities clipped/normalized by common.normalize_probs",
        "total": {"n": int(len(delta_ll)), "mean": float(delta_ll.mean()), "sum": total_delta_sum},
        "by_winner_status": by_winner,
        "by_7g_top1_top2_probability_margin_quartile": by_margin,
        "by_true_family": by_family,
        "by_true_class": by_class,
        "decomposition_sum_checks": decomposition_sums,
    }

    folds: dict[str, Any] = {}
    fold_cols = [column for column in ("fold", "r06_dev_fold", "dev_fold") if column in dev.columns]
    if fold_cols:
        folds_raw = pd.to_numeric(dev[fold_cols[0]], errors="raise").to_numpy()
        for fold in sorted(np.unique(folds_raw).tolist()):
            mask = folds_raw == fold
            folds[str(int(fold))] = {
                "n": int(mask.sum()),
                "7g": {
                    "balanced_accuracy_18": float(np.mean(pred7[mask] == y_idx[mask])),
                    "multi_class_log_loss": float(nll7[mask].mean()),
                },
                "B8": {
                    "balanced_accuracy_18": float(np.mean(pred8[mask] == y_idx[mask])),
                    "multi_class_log_loss": float(nll8[mask].mean()),
                },
                "delta_B8_minus_7g": {
                    "balanced_accuracy_18": float(np.mean(pred8[mask] == y_idx[mask]) - np.mean(pred7[mask] == y_idx[mask])),
                    "multi_class_log_loss": float(nll8[mask].mean() - nll7[mask].mean()),
                },
            }

    prompt_report: dict[str, Any] | None = None
    bootstrap: dict[str, Any] | None = None
    if include_prompt_analyses:
        if "prompt_id" not in dev.columns:
            raise ValueError("Dev has no prompt_id for prompt-cluster bootstrap")
        prompt_deltas: list[int] = []
        for _, rows in dev.groupby(dev["prompt_id"].astype(str), sort=True):
            indexes = rows.index.to_numpy(dtype=np.int64)
            prompt_deltas.append(int(np.sum(correct8[indexes]) - np.sum(correct7[indexes])))
        prompt_counts = Counter(prompt_deltas)
        prompt_report = {
            "n_prompts": len(prompt_deltas),
            "hit_delta_values_sorted_without_prompt_identifiers": sorted(prompt_deltas),
            "counts_by_hit_delta": {str(key): int(prompt_counts[key]) for key in sorted(prompt_counts)},
            "mean": float(np.mean(prompt_deltas)) if prompt_deltas else 0.0,
            "median": float(np.median(prompt_deltas)) if prompt_deltas else 0.0,
            "min": int(min(prompt_deltas)) if prompt_deltas else 0,
            "max": int(max(prompt_deltas)) if prompt_deltas else 0,
            "total_hit_delta": int(sum(prompt_deltas)),
        }
        bootstrap = paired_prompt_cluster_bootstrap(dev, p8, p7)

    return {
        "n_rows": int(len(dev)),
        "class_order": list(LABELS),
        "metrics": {
            name: {
                "exact_hits": int(metric["exact_hits"]),
                "balanced_accuracy_18": float(metric["balanced_accuracy_18"]),
                "macro_f1": float(metric["macro_f1"]),
                "multi_class_log_loss": float(metric["multi_class_log_loss"]),
            }
            for name, metric in (("7g", metrics7), ("B8", metrics8))
        },
        "row_state_counts": state_counts,
        "paired_transition_matrix": {
            "state_order": list(STATES),
            "counts": {
                from_state: {
                    to_state: int(transition[i, j])
                    for j, to_state in enumerate(STATES)
                }
                for i, from_state in enumerate(STATES)
            },
            "row_marginals": {state: int(row_marginals[i]) for i, state in enumerate(STATES)},
            "column_marginals": {state: int(column_marginals[i]) for i, state in enumerate(STATES)},
            "total": int(transition.sum()),
            "rescued_hits": rescued,
            "spoiled_hits": spoiled,
            "net_hit_delta": rescued - spoiled,
        },
        "family_error_accounting": {
            "7g": {"family_hits": family_hits7, "within_family_errors": within7, "cross_family_errors": cross7},
            "B8": {"family_hits": family_hits8, "within_family_errors": within8, "cross_family_errors": cross8},
        },
        "confusion_matrices": {
            "axis_order": "true rows, predicted columns; canonical class order",
            "class_order": list(LABELS),
            "7g": confusion7.astype(int).tolist(),
            "B8": confusion8.astype(int).tolist(),
            "delta_B8_minus_7g": confusion_delta.astype(int).tolist(),
        },
        "audit_error_pairs": _audit_pair_counts(y_idx, pred7, pred8),
        "top_individual_off_diagonal_pair_deltas": _top_off_diagonal_pair_deltas(confusion_delta),
        "delta_ll_decomposition": delta_ll_report,
        "paired_prompt_cluster_bootstrap_B8_vs_7g": bootstrap,
        "per_fold_deltas": folds,
        "prompt_level_hit_delta_distribution": prompt_report,
    }


def run_replay(root: pathlib.Path, c2_dir: pathlib.Path, output_path: pathlib.Path) -> dict[str, Any]:
    root = pathlib.Path(root).resolve()
    c2_dir = pathlib.Path(c2_dir)
    output_path = pathlib.Path(output_path)
    if not output_path.is_absolute():
        output_path = root / output_path

    datasets = verify_r06_split_and_load_datasets(root)
    dev = datasets["dev"].copy().reset_index(drop=True)
    if len(dev) != 900 or dev["id"].astype(str).nunique() != 900:
        raise ValueError("Verified Dev must contain exactly 900 unique IDs")
    group_probs, baseline_sources = _load_baseline_groups(root, dev)
    c2_probs, c2_audit = _load_c2(root, c2_dir, dev)
    group_names = sorted(group_probs)
    if len(group_names) != 7:
        raise ValueError(f"Expected seven baseline groups, found {len(group_names)}")
    p7 = logpool_probs([group_probs[name] for name in group_names])
    p8 = logpool_probs([group_probs[name] for name in group_names] + [c2_probs])
    analysis = analyze_replay(dev, p7, p8, include_prompt_analyses=True, assert_w1=True)

    result = {
        "task": "NTL-R07 Astra-1 Order 0 C2 OOF replay",
        "scope": scope_metadata(),
        "input_verification": {
            "baseline_manifest": str(BASELINE_SUMMARY),
            "baseline_group_count": len(group_names),
            "baseline_source_count": len(baseline_sources),
            "baseline_sources": baseline_sources,
            "C2": c2_audit,
            "join_contract": "all OOF tables joined one-to-one by id; fold and model equality checked",
        },
        **analysis,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return result


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--c2-dir", type=pathlib.Path, default=DEFAULT_C2_DIR)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUTPUT)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    result = run_replay(args.root, args.c2_dir, args.out)
    print(
        json.dumps(
            {
                "output": str(args.out),
                "metrics": result["metrics"],
                "family_error_accounting": result["family_error_accounting"],
                "paired_transition_matrix": result["paired_transition_matrix"],
                "delta_ll_total": result["delta_ll_decomposition"]["total"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
