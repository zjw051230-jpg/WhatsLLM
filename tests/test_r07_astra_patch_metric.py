"""Fast synthetic CPU tests for the R07-NP metric primitives and cold reload."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from whatsllm.experiments.r07 import astra_patch_metric as metric_module
from whatsllm.experiments.r07.astra_patch_metric import (
    LABELS,
    alternating_support_query,
    balanced_ce_indices_and_weights,
    build_present_pair_examples,
    build_support_bank,
    complete_prompt_mask,
    expand_passage_weights,
    fit_bounded_soft_nap,
    kish_effective_n,
    load_fold_state,
    passage_level_weights,
    pair_balanced_logistic_loss,
    predict_rowwise,
    save_fold_state,
    shrink_cluster_center,
    train_metric_head,
)


def make_rows(*, include_p2: bool = True, dim: int = 8) -> tuple[pd.DataFrame, np.ndarray]:
    """Four complete eligible prompt groups plus one optional incomplete P2 group."""
    rng = np.random.default_rng(73)
    records: list[dict[str, object]] = []
    vectors: list[np.ndarray] = []
    group_specs = [
        ("official", "off::o0", LABELS),
        ("official", "off::o1", LABELS),
        ("p1", "p1::p0", LABELS),
        ("p1", "p1::p1", LABELS),
    ]
    if include_p2:
        group_specs.append(("p2", "p2::partial", (LABELS[0], LABELS[1])))
    class_directions = rng.normal(size=(len(LABELS), dim))
    prompt_directions = {key: rng.normal(size=dim) for _, key, _ in group_specs}
    for source, prompt_key, labels in group_specs:
        for label in labels:
            row_i = len(records)
            records.append({
                "id": f"{prompt_key}::{label}",
                "prompt_id": prompt_key.split("::", 1)[1],
                "prompt_key": prompt_key,
                "source_group": source,
                "model": label,
                "sent_count": 2,
                "clause_count": 2,
                "is_truncated": False,
            })
            class_i = LABELS.index(label)
            vectors.append((class_directions[class_i] + 0.2 * prompt_directions[prompt_key] + 0.1 * rng.normal(size=dim)).astype(np.float32))
    return pd.DataFrame.from_records(records), np.stack(vectors)


def make_feature_pair(rows: pd.DataFrame, *, dim: int = 8, max_spans: int = 8) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rng = np.random.default_rng(991)
    n = len(rows)
    result = []
    for backbone_shift in (0.0, 0.3):
        whole = (rng.normal(size=(n, dim)) + backbone_shift).astype(np.float32)
        sent = rng.normal(size=(n, max_spans, dim)).astype(np.float32)
        clause = rng.normal(size=(n, max_spans, dim)).astype(np.float32)
        sent_scrambled = rng.normal(size=(n, max_spans, dim)).astype(np.float32)
        clause_scrambled = rng.normal(size=(n, max_spans, dim)).astype(np.float32)
        counts_sent = rows["sent_count"].to_numpy(dtype=np.int64)
        counts_clause = rows["clause_count"].to_numpy(dtype=np.int64)
        result.append({
            "whole": whole,
            "sent_pairs": sent,
            "clauses": clause,
            "sent_pairs_scrambled": sent_scrambled,
            "clauses_scrambled": clause_scrambled,
            "sent_counts": counts_sent,
            "clause_counts": counts_clause,
        })
    return result[0], result[1]


class TestSoftNAP(unittest.TestCase):
    def test_bounds_symmetry_orthogonal_gain_and_p2_exclusion(self) -> None:
        rows, whole = make_rows(include_p2=True, dim=10)
        result = fit_bounded_soft_nap(whole, rows)
        self.assertTrue(np.array_equal(result.A, result.A.T))
        eigenvalues = np.linalg.eigvalsh(result.A)
        self.assertTrue(np.all(eigenvalues >= 0.25 - 1e-6))
        self.assertTrue(np.all(eigenvalues <= 1.0 + 1e-6))
        self.assertEqual(len(result.complete_prompt_keys), 4)
        self.assertFalse(any(key.startswith("p2::") for key in result.complete_prompt_keys))
        self.assertEqual(int((~complete_prompt_mask(rows)).sum()), 2)

        basis = result.eigenvectors
        if basis.shape[1] < result.A.shape[0]:
            _, _, vh = np.linalg.svd(basis.T, full_matrices=True)
            orthogonal = vh[basis.shape[1]:].T
            np.testing.assert_allclose(result.A @ orthogonal, orthogonal, atol=1e-6, rtol=0)
            np.testing.assert_allclose(orthogonal.T @ result.A @ orthogonal, np.eye(orthogonal.shape[1]), atol=1e-6, rtol=0)

        base_mask = rows["source_group"].isin(("official", "p1")).to_numpy()
        without_p2 = fit_bounded_soft_nap(whole[base_mask], rows.loc[base_mask].reset_index(drop=True))
        np.testing.assert_array_equal(result.A, without_p2.A)
        np.testing.assert_array_equal(result.mu, without_p2.mu)
        np.testing.assert_array_equal(result.S_p, without_p2.S_p)
        np.testing.assert_array_equal(result.S_w, without_p2.S_w)

    def test_no_soft_nap_keeps_identity(self) -> None:
        rows, whole = make_rows(include_p2=False, dim=7)
        result = fit_bounded_soft_nap(whole, rows, no_soft_nap=True)
        np.testing.assert_array_equal(result.A, np.eye(7, dtype=np.float32))


class TestAlternatingSplit(unittest.TestCase):
    def test_support_query_prompts_are_disjoint_each_epoch(self) -> None:
        rows, _ = make_rows(include_p2=True)
        for epoch in range(12):
            support, query, support_keys, query_keys = alternating_support_query(rows, seed=20261207, fold=3, epoch=epoch)
            self.assertFalse(support_keys.intersection(query_keys))
            self.assertFalse(set(rows.iloc[support]["prompt_key"]).intersection(rows.iloc[query]["prompt_key"]))
            self.assertEqual(set(rows.iloc[support]["prompt_key"]), set(support_keys))
            self.assertEqual(set(rows.iloc[query]["prompt_key"]), set(query_keys))


class TestSupportMassAndP2(unittest.TestCase):
    def test_passage_mass_is_patch_count_invariant_and_p2_is_masked(self) -> None:
        rows, whole = make_rows(include_p2=True, dim=6)
        counts = np.ones(len(rows), dtype=np.int64)
        # Two official passages of each class receive equal passage mass; vary
        # their patch counts to prove eight spans do not create eight votes.
        class0 = np.flatnonzero((rows["source_group"].to_numpy() == "official") & (rows["model"].to_numpy() == LABELS[0]))
        self.assertEqual(len(class0), 2)
        counts[class0[0]] = 8
        counts[class0[1]] = 1
        row_ids, _, span_weights, passage_ids = expand_passage_weights(rows, counts)
        totals = {int(i): float(span_weights[passage_ids == pid].sum()) for i, pid in zip(row_ids, passage_ids)}
        self.assertAlmostEqual(totals[int(class0[0])], totals[int(class0[1])], places=12)

        selected, targets, ce_weights = balanced_ce_indices_and_weights(rows)
        self.assertFalse((rows.iloc[selected]["source_group"].to_numpy() == "p2").any())
        self.assertEqual(len(selected), 4 * len(LABELS))
        self.assertEqual(len(targets), len(selected))
        self.assertAlmostEqual(float(ce_weights.sum()), 1.0, places=6)

        features = {
            "whole": whole,
            "sent": np.random.default_rng(2).normal(size=(len(rows), 8, 6)).astype(np.float32),
            "clause": np.random.default_rng(3).normal(size=(len(rows), 8, 6)).astype(np.float32),
        }
        observed_fit_masses: list[tuple[float, float]] = []
        real_kmeans = metric_module.weighted_spherical_kmeans

        def capture_fit_weights(x: np.ndarray, weights: np.ndarray, passage_ids: np.ndarray, **kwargs: object):
            if len(x) == 11 and not observed_fit_masses:
                observed_fit_masses.append((float(weights[passage_ids == 0].sum()), float(weights[passage_ids == 1].sum())))
            return real_kmeans(x, weights, passage_ids, **kwargs)

        with patch.object(metric_module, "weighted_spherical_kmeans", side_effect=capture_fit_weights):
            bank = build_support_bank(
                rows,
                {"whole": features["whole"], "sent": features["sent"], "clause": features["clause"]},
                {"whole": np.ones(len(rows), dtype=np.int64), "sent": counts, "clause": counts},
                seed=19,
                max_iter=8,
            )
        self.assertEqual(len(observed_fit_masses), 1)
        self.assertAlmostEqual(observed_fit_masses[0][0], observed_fit_masses[0][1], places=12)
        self.assertTrue(all("p2::" not in passage_id for passage_id in bank.support_ids))
        self.assertNotIn("p2::partial", bank.support_prompt_keys)
        for source_mass in bank.source_mass_by_class.values():
            self.assertAlmostEqual(source_mass["official"], 2 / 3, places=10)
            self.assertAlmostEqual(source_mass["p1"], 1 / 3, places=10)

        pairs = build_present_pair_examples(rows.reset_index(drop=True))
        p2_rows = [i for i, key in enumerate(pairs.prompt_keys) if key == "p2::partial"]
        self.assertEqual(len(p2_rows), 1)
        p2_pair = p2_rows[0]
        self.assertEqual((int(pairs.class_a[p2_pair]), int(pairs.class_b[p2_pair])), (0, 1))
        self.assertFalse(any(key == "p2::partial" and 2 in (int(a), int(b)) for key, a, b in zip(pairs.prompt_keys, pairs.class_a, pairs.class_b)))
        logits = torch.tensor(np.random.default_rng(28).normal(size=(len(rows), len(LABELS))), dtype=torch.float32, requires_grad=True)
        pair_loss = pair_balanced_logistic_loss(logits, rows)
        self.assertGreater(float(pair_loss.detach()), 0.0)
        pair_loss.backward()
        p2_row_indices = np.flatnonzero(rows["prompt_key"].to_numpy() == "p2::partial")
        self.assertTrue(torch.any(logits.grad[p2_row_indices[0], :2].abs() > 0))
        self.assertTrue(torch.all(logits.grad[p2_row_indices[0], 2:].abs() == 0))


class TestKishShrinkage(unittest.TestCase):
    def test_kish_formula_and_empty_cluster_fallback(self) -> None:
        weights = np.asarray([1.0, 1.0, 2.0])
        self.assertAlmostEqual(kish_effective_n(weights), 16.0 / 6.0, places=12)
        cluster_mean = np.asarray([1.0, 0.0, 0.0])
        class_mean = np.asarray([0.0, 1.0, 0.0])
        n_eff = 2.5
        expected = n_eff * cluster_mean + 8.0 * class_mean
        expected = expected / np.linalg.norm(expected)
        actual = shrink_cluster_center(cluster_mean, class_mean, n_eff)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)
        fallback = shrink_cluster_center(None, class_mean, 0.0)
        np.testing.assert_array_equal(fallback, np.asarray([0.0, 1.0, 0.0], dtype=np.float32))


class TestColdReload(unittest.TestCase):
    def test_synthetic_fold_npz_reload_repeat_and_order_parity(self) -> None:
        rows, _ = make_rows(include_p2=True, dim=8)
        mb, deb = make_feature_pair(rows, dim=8, max_spans=8)
        state, diagnostics = train_metric_head(
            rows,
            mb,
            deb,
            fold=1,
            seed=911,
            epochs=12,
            output_dim=4,
            k=3,
            n_init=5,
            device="cpu",
        )
        self.assertEqual(len(diagnostics["support_query_checks"]), 12)
        self.assertTrue(all(item["overlap"] == 0 for item in diagnostics["support_query_checks"]))
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "fold_state.npz"
            save_fold_state(state, state_path)
            with np.load(state_path, allow_pickle=False) as saved:
                self.assertFalse(any(saved[name].dtype == object for name in saved.files))
            cold = load_fold_state(state_path)
            original = predict_rowwise(state, mb, deb, [0, 1, 5, 22])
            repeated = predict_rowwise(cold, mb, deb, [0, 1, 5, 22])
            permuted = predict_rowwise(cold, mb, deb, [22, 5, 1, 0])[::-1]
            self.assertLessEqual(float(np.max(np.abs(original - repeated))), 1e-5)
            self.assertLessEqual(float(np.max(np.abs(repeated - permuted))), 1e-5)
            self.assertEqual(int(np.count_nonzero(original.argmax(axis=1) != permuted.argmax(axis=1))), 0)


if __name__ == "__main__":
    unittest.main()
