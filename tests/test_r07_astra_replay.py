from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from whatsllm.experiments.r07.astra_replay import (
    LABELS,
    align_oof_by_id,
    analyze_replay,
    probability_matrix,
    verify_manifest_sha256,
)
from whatsllm.experiments.r07.common import logpool_probs


def _fixture(seed: int = 20261207):
    rng = np.random.default_rng(seed)
    rows = []
    for prompt_index in range(4):
        for label_index, label in enumerate(LABELS):
            rows.append(
                {
                    "id": f"dev-{prompt_index:02d}-{label_index:02d}",
                    "prompt_id": f"p-{prompt_index:02d}",
                    "r06_dev_fold": prompt_index % 2,
                    "model": label,
                }
            )
    dev = pd.DataFrame(rows)
    group_probs = []
    for group_index in range(7):
        logits = rng.normal(0.0, 0.35, size=(len(dev), len(LABELS)))
        logits[np.arange(len(dev)), np.tile(np.arange(len(LABELS)), 4)] += 0.25 + group_index * 0.015
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        group_probs.append(exp / exp.sum(axis=1, keepdims=True))
    c2_logits = rng.normal(0.0, 0.45, size=(len(dev), len(LABELS)))
    c2_logits[np.arange(len(dev)), np.tile(np.arange(len(LABELS)), 4)] += 0.4
    c2_exp = np.exp(c2_logits - c2_logits.max(axis=1, keepdims=True))
    c2_probs = c2_exp / c2_exp.sum(axis=1, keepdims=True)
    p7 = logpool_probs(group_probs)
    p8 = logpool_probs(group_probs + [c2_probs])
    return dev, p7, p8, c2_probs


def _oof_frame(dev: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    frame = dev[["id", "model", "r06_dev_fold"]].copy()
    for i in range(len(LABELS)):
        frame[f"prob_{i:02d}"] = probs[:, i]
    return frame


def test_id_shuffled_oof_join_preserves_metrics_and_transition_counts():
    dev, p7, p8, _ = _fixture()
    oof7 = _oof_frame(dev, p7)
    oof8 = _oof_frame(dev, p8)
    aligned7 = align_oof_by_id(dev, oof7, source_name="7g")
    aligned8 = align_oof_by_id(dev, oof8, source_name="B8")
    summary = analyze_replay(dev, probability_matrix(aligned7), probability_matrix(aligned8), include_prompt_analyses=False)

    shuffled7 = oof7.sample(frac=1, random_state=12).reset_index(drop=True)
    shuffled8 = oof8.sample(frac=1, random_state=98).reset_index(drop=True)
    shuffled_aligned7 = align_oof_by_id(dev, shuffled7, source_name="7g shuffled")
    shuffled_aligned8 = align_oof_by_id(dev, shuffled8, source_name="B8 shuffled")
    shuffled_summary = analyze_replay(
        dev,
        probability_matrix(shuffled_aligned7),
        probability_matrix(shuffled_aligned8),
        include_prompt_analyses=False,
    )

    assert summary["metrics"] == shuffled_summary["metrics"]
    assert summary["row_state_counts"] == shuffled_summary["row_state_counts"]
    assert summary["paired_transition_matrix"] == shuffled_summary["paired_transition_matrix"]


def test_duplicate_id_raises_value_error():
    dev, p7, _, _ = _fixture()
    oof = _oof_frame(dev, p7)
    oof.loc[oof.index[-1], "id"] = oof.loc[oof.index[0], "id"]
    with pytest.raises(ValueError, match="duplicate IDs"):
        align_oof_by_id(dev, oof, source_name="duplicate")


def test_missing_id_raises_value_error():
    dev, p7, _, _ = _fixture()
    oof = _oof_frame(dev, p7).iloc[:-1].copy()
    with pytest.raises(ValueError, match="ID mismatch"):
        align_oof_by_id(dev, oof, source_name="missing")


@pytest.mark.parametrize("column,value,match", [("r06_dev_fold", 99, "fold mismatch"), ("model", "not-a-class", "model label mismatch")])
def test_fold_or_label_mismatch_raises_value_error(column, value, match):
    dev, p7, _, _ = _fixture()
    oof = _oof_frame(dev, p7)
    oof.loc[oof.index[0], column] = value
    with pytest.raises(ValueError, match=match):
        align_oof_by_id(dev, oof, source_name="mismatched")


def test_transition_and_delta_ll_decompositions_conserve_exactly():
    dev, p7, p8, _ = _fixture(seed=81)
    result = analyze_replay(dev, p7, p8, include_prompt_analyses=False)
    transition = result["paired_transition_matrix"]
    assert sum(sum(row.values()) for row in transition["counts"].values()) == len(dev)
    accounting = result["family_error_accounting"]
    assert accounting["B8"]["within_family_errors"] + accounting["B8"]["cross_family_errors"] == len(dev) - result["metrics"]["B8"]["exact_hits"]
    assert transition["rescued_hits"] - transition["spoiled_hits"] == result["metrics"]["B8"]["exact_hits"] - result["metrics"]["7g"]["exact_hits"]

    delta_ll = result["delta_ll_decomposition"]
    total = delta_ll["total"]["sum"]
    assert sum(bucket["sum"] for bucket in delta_ll["by_7g_top1_top2_probability_margin_quartile"].values()) == pytest.approx(total, abs=1e-12)
    assert sum(bucket["sum"] for bucket in delta_ll["by_winner_status"].values()) == pytest.approx(total, abs=1e-12)
    assert sum(bucket["sum"] for bucket in delta_ll["by_true_family"].values()) == pytest.approx(total, abs=1e-12)
    assert sum(bucket["sum"] for bucket in delta_ll["by_true_class"].values()) == pytest.approx(total, abs=1e-12)
    assert [delta_ll["by_7g_top1_top2_probability_margin_quartile"][f"Q{i}"]["n"] for i in range(1, 5)] == [18, 18, 18, 18]


def test_manifest_sha256_mismatch_raises_value_error(tmp_path: pathlib.Path):
    artifact = tmp_path / "oof.parquet"
    artifact.write_bytes(b"synthetic-oof")
    manifest = {"files": [{"path": "oof.parquet", "sha256": "0" * 64}]}
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_manifest_sha256(artifact, manifest, required=True)
