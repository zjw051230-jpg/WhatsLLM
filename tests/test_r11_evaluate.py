from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from whatsllm.experiments.r11.evaluate import (
    bootstrap_draws,
    evaluate_r11,
    fuse_p0_q,
    load_aligned_oof_logits,
    paired_bootstrap,
    row_metrics,
    softmax_logits,
)
from whatsllm.experiments.r11.branches_pn import (
    N_A_BOUNDS,
    discover_r10_double_excluded_ancestors,
    fit_n_calibrator,
)
from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r11.contracts import R11ContractError, write_numeric_npz


class R11EvaluateTests(unittest.TestCase):
    def test_fusion_identity_and_stable_probability_floor(self):
        rng = np.random.Generator(np.random.PCG64(8))
        p0 = rng.dirichlet(np.ones(18), size=20)
        np.testing.assert_allclose(fuse_p0_q(p0, p0), p0, atol=1e-12, rtol=0.0)
        logits = rng.normal(size=(20, 18))
        q = softmax_logits(logits)
        self.assertTrue(np.isfinite(q).all())
        self.assertTrue(np.all(q > 0))
        np.testing.assert_allclose(q.sum(axis=1), 1.0, atol=1e-14, rtol=0.0)

    def test_bootstrap_hash_and_self_comparison_zero(self):
        draws, digest = bootstrap_draws()
        self.assertEqual(draws.shape, (2000, 50))
        self.assertEqual(digest, "e55537e131209dcbb9afaa5983f1a8613c5b63abe3ce0e3320b493e0e87c28ec")
        hits = np.arange(50, dtype=np.int64) % 19
        ll = np.linspace(0.1, 2.0, 50)
        result = paired_bootstrap(hits, hits, ll, ll, draws=draws, draw_sha256=digest)
        self.assertEqual(result["hits_delta"], 0)
        self.assertEqual(result["hit_delta_ci_95"], [0, 0])
        self.assertEqual(result["ll_delta"], 0.0)
        self.assertEqual((result["bootstrap_wins"], result["bootstrap_ties"], result["bootstrap_losses"]), (0, 2000, 0))

    def test_row_metrics_report_ba_macro_f1_and_true_group_conditional_ll(self):
        labels = np.arange(18, dtype=np.int64)
        logits = np.full((18, 18), -20.0)
        logits[np.arange(18), labels] = 20.0
        score = row_metrics(softmax_logits(logits), labels)
        self.assertEqual(score["hits"], 18)
        self.assertEqual(score["ba"], 1.0)
        self.assertEqual(score["macro_f1"], 1.0)
        self.assertLess(score["ll"], 2e-11)
        self.assertLess(score["true_group_conditional_ll"], 2e-11)

    def test_nested_n_uses_lower_A_bound_and_cleanly_skips_missing_ancestors(self):
        labels = np.tile(np.arange(18, dtype=np.int64), 40)
        anchor = np.full((720, 18), 0.05 / 17.0, dtype=np.float64)
        anchor[np.arange(720), (labels + 1) % 18] = 0.95
        c02 = np.full((720, 18), 1.0 / 18.0, dtype=np.float64)
        fitted = fit_n_calibrator(anchor, c02, labels)
        self.assertEqual(N_A_BOUNDS, (0.1, 1.5))
        self.assertGreaterEqual(fitted["joint"]["A"], 0.1)
        self.assertLessEqual(fitted["joint"]["A"], 1.5)
        self.assertTrue(fitted["joint"]["at_A_lower"] or fitted["joint"]["A"] < 0.5)
        with tempfile.TemporaryDirectory() as temp:
            discovery = discover_r10_double_excluded_ancestors(temp)
            self.assertEqual(discovery["status"], "SKIP_MISSING_ANCESTOR")

    def test_complete_oof_evaluation_writes_safe_reports(self):
        ids, prompts, folds, labels = [], [], [], []
        for fold in range(5):
            for prompt_ix in range(10):
                prompt = f"P-{fold}-{prompt_ix:02d}"
                for label_ix, label in enumerate(CANONICAL_LABELS):
                    ids.append(f"row-{len(ids)}")
                    prompts.append(prompt)
                    folds.append(fold)
                    labels.append(label)
        y = np.asarray([CANONICAL_LABELS.index(label) for label in labels])
        rng = np.random.Generator(np.random.PCG64(20261207))
        p0_logits = rng.normal(size=(900, 18))
        p0 = softmax_logits(p0_logits)
        arms = {}
        for arm in ("F", "FM", "L", "M", "X"):
            arms[arm] = {
                20261207: rng.normal(size=(900, 18)),
                20261208: rng.normal(size=(900, 18)),
            }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            out = root / "runs" / "NTL-R11" / "evaluation"
            result = evaluate_r11(ids=ids, prompt_ids=prompts, folds=folds, labels=labels,
                                  p0_probabilities=p0, seed_logits=arms, output_dir=out,
                                  project_root=root)
            for name in ("metrics.csv", "per_fold.csv", "per_class.csv", "paired_bootstrap.csv", "switches.csv",
                         "aggregate_confusion.json", "mechanism_ablation.json", "CANDIDATES.json", "report.json"):
                self.assertTrue((out / name).is_file(), name)
            report = __import__("json").loads((out / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["rows"], 900)
            self.assertEqual(report["prompts"], 50)
            with (out / "switches.csv").open(encoding="utf-8") as stream:
                rows = list(__import__("csv").DictReader(stream))
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(int(row["rescue"]) - int(row["loss"]), int(row["net_hits"]))
                self.assertEqual(row["taxonomy_sum_ok"], "True")
            self.assertTrue(any(row["contrast"] == "(M-L)-(FM-F)" for row in result["bootstrap"]))
            with self.assertRaises(Exception):
                evaluate_r11(ids=ids, prompt_ids=prompts, folds=folds, labels=labels,
                             p0_probabilities=p0, seed_logits=arms, output_dir=out,
                             project_root=root)

    def test_oof_archive_loader_checks_row_keys_before_scoring(self):
        ids, prompts, folds, labels = [], [], [], []
        for fold in range(5):
            for prompt_ix in range(10):
                prompt = f"D-{fold}-{prompt_ix}"
                for label in CANONICAL_LABELS:
                    ids.append(f"row-{len(ids)}"); prompts.append(prompt); folds.append(fold); labels.append(label)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            archives = {}
            for seed in (20261207, 20261208):
                path = root / f"seed-{seed}.npz"
                write_numeric_npz(path, ids=np.asarray(ids), prompts=np.asarray(prompts),
                    folds=np.asarray(folds, dtype=np.int64), labels=np.asarray(labels),
                    logits=np.zeros((900, 18), dtype=np.float64))
                archives[seed] = path
            loaded = load_aligned_oof_logits({"M": archives}, expected_ids=ids,
                expected_prompt_ids=prompts, expected_folds=folds, expected_labels=labels)
            self.assertEqual(loaded["M"][20261207].shape, (900, 18))
            bad = root / "misordered.npz"
            order = np.arange(900)[::-1]
            write_numeric_npz(bad, ids=np.asarray(ids)[order], prompts=np.asarray(prompts)[order],
                folds=np.asarray(folds, dtype=np.int64)[order], labels=np.asarray(labels)[order],
                logits=np.zeros((900, 18), dtype=np.float64))
            with self.assertRaises(R11ContractError):
                load_aligned_oof_logits({"M": {20261207: bad, 20261208: archives[20261208]}},
                    expected_ids=ids, expected_prompt_ids=prompts, expected_folds=folds, expected_labels=labels)


if __name__ == "__main__":
    unittest.main()
