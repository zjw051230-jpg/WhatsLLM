"""Focused contracts for R06A M7C-0 and isolated stress noise selection."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r06a.m7c0_atlas_ngram import (
    ARM_TEMPERATURES,
    RUNS_ROOT,
    SIBLING_TRIPLES,
    TRAINING_SCOPE,
    SUBMISSION_SCOPE,
    WeightedSourceConditionedNgramLM,
    _check_calibrator_state,
    _inner_fold_by_prompt,
    _metadata_bytes,
    assert_nested_disjointness,
    fit_a1_tb,
    load_r06a_inputs,
    scoring_arms,
    verify_unweighted_parity,
)
from whatsllm.experiments.r06a.label_noise_stress import (
    STRESS_ROOT,
    apply_noise_design,
    noise_design,
)


class R06AM7C0ScoringTests(unittest.TestCase):
    def test_c0_legacy_parity_and_exact_arm_formulas(self) -> None:
        self.assertLess(verify_unweighted_parity(), 1e-10)
        toy = np.asarray(
            [
                [-0.1, -0.3, -0.7] + [-1.1] * 15,
                [-0.4, -0.2, -0.9] + [-1.3] * 15,
                [-0.2, -0.8, -0.5] + [-1.0] * 15,
            ],
            dtype=np.float64,
        )
        actual, saturation = scoring_arms(toy, n_observed=2)
        expected_c0 = toy.sum(axis=0) / 2.0
        expected_c1 = np.zeros(18)
        expected_c1n = np.zeros(18)
        expected_c2 = np.zeros(18)
        counts = {"C1": {str(t): 0 for t in ARM_TEMPERATURES["C1"]}, "C1n": {str(t): 0 for t in ARM_TEMPERATURES["C1n"]}}
        for position in range(toy.shape[0]):
            for candidate in range(18):
                rival_gaps = [max(toy[position, rival] - toy[position, candidate], 0.0) for rival in range(18) if rival != candidate]
                signed = [np.clip(toy[position, candidate] - toy[position, rival], -2.0, 2.0) for rival in range(18) if rival != candidate]
                expected_c2[candidate] += sum(signed) / 17.0 / toy.shape[0]
                for temperature in ARM_TEMPERATURES["C1"]:
                    value = math.exp(-sum(rival_gaps) / temperature)
                    expected_c1[candidate] += value / (len(ARM_TEMPERATURES["C1"]) * toy.shape[0])
                    counts["C1"][str(temperature)] += int(value < 0.01)
                for temperature in ARM_TEMPERATURES["C1n"]:
                    value = math.exp(-sum(rival_gaps) / (17.0 * temperature))
                    expected_c1n[candidate] += value / (len(ARM_TEMPERATURES["C1n"]) * toy.shape[0])
                    counts["C1n"][str(temperature)] += int(value < 0.01)
        np.testing.assert_allclose(actual["C0"], expected_c0, rtol=0, atol=1e-14)
        np.testing.assert_allclose(actual["C1"], expected_c1, rtol=0, atol=1e-14)
        np.testing.assert_allclose(actual["C1n"], expected_c1n, rtol=0, atol=1e-14)
        np.testing.assert_allclose(actual["C2"], expected_c2, rtol=0, atol=1e-14)
        for arm in ("C1", "C1n"):
            for temperature in ARM_TEMPERATURES[arm]:
                expected_fraction = counts[arm][str(temperature)] / (toy.shape[0] * 18)
                self.assertAlmostEqual(saturation[arm][str(temperature)]["fraction_below_0_01"], expected_fraction)

    def test_finite_tensor_and_literal_zero_sum_bias_after_json(self) -> None:
        labels = [CANONICAL_LABELS[0], CANONICAL_LABELS[1], CANONICAL_LABELS[2]]
        model = WeightedSourceConditionedNgramLM(
            unit="utf8_byte", order=5, alpha=0.05, interp_weights=[0.05, 0.10, 0.15, 0.25, 0.45]
        ).fit(["x", "short", "é"], labels, [1.0, 0.5, 2.0])
        for text in ("", "unseen λ text", "a" * 100):
            tensor = model.positionwise_log_likelihoods(text)
            self.assertEqual(tensor.shape, (len(text.encode("utf-8")) + 1, 18))
            self.assertTrue(np.isfinite(tensor).all())
        rng = np.random.default_rng(20261207)
        scores = rng.normal(size=(180, 18))
        state = fit_a1_tb(scores, list(CANONICAL_LABELS) * 10, l2_reg=0.05)
        reloaded = json.loads(json.dumps(state, allow_nan=False))
        bias = _check_calibrator_state(reloaded)
        self.assertEqual(sum(float(value) for value in reloaded["bias"].values()), 0.0)
        self.assertEqual(float(np.sum(bias, dtype=np.float64)), 0.0)
        self.assertLessEqual(float(np.max(np.abs(bias))), 5.0)

    def test_nested_four_by_ten_prompt_disjointness(self) -> None:
        outer_train = pd.DataFrame({"id": [f"d{i}" for i in range(40)], "prompt_id": [f"p{i}" for i in range(40)]})
        outer_val = pd.DataFrame({"id": [f"v{i}" for i in range(10)], "prompt_id": [f"q{i}" for i in range(10)]})
        assignments = _inner_fold_by_prompt(outer_train.prompt_id.tolist(), seed=17)
        self.assertEqual(sorted(pd.Series(assignments).value_counts().tolist()), [10, 10, 10, 10])
        for fold in range(4):
            inner_val = outer_train.loc[outer_train.prompt_id.map(assignments) == fold].reset_index(drop=True)
            inner_train = outer_train.loc[outer_train.prompt_id.map(assignments) != fold].reset_index(drop=True)
            self.assertEqual(len(inner_val), 10)
            self.assertEqual(len(inner_train), 30)
            assert_nested_disjointness(outer_train, outer_val, inner_train, inner_val)
        contaminated = pd.concat([outer_train.iloc[:29], outer_val.iloc[:1]], ignore_index=True)
        with self.assertRaises(AssertionError):
            assert_nested_disjointness(outer_train, outer_val, contaminated, outer_train.iloc[29:].reset_index(drop=True))


class R06AM7C0ArtifactTests(unittest.TestCase):
    @staticmethod
    def _file_snapshot(root: Path) -> dict[str, str]:
        return {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*")
            if path.is_file()
        } if root.exists() else {}

    def test_all_eight_oofs_are_dev50_tagged_and_cold_start_reproducible(self) -> None:
        dev, _external, split_sha = load_r06a_inputs()
        expected_ids = dev.id.astype(str).tolist()
        for unit in ("byte", "char"):
            for arm in ("C0", "C1", "C1n", "C2"):
                run_dir = RUNS_ROOT / f"M7C0_{unit}_{arm}"
                oof_path = run_dir / "oof.parquet"
                self.assertTrue(oof_path.exists(), str(oof_path))
                table = pq.read_table(oof_path)
                frame = table.to_pandas()
                metadata = table.schema.metadata or {}
                self.assertEqual(len(frame), 900)
                self.assertEqual(frame.id.astype(str).tolist(), expected_ids)
                self.assertEqual(json.loads(metadata[b"training_scope"].decode()), TRAINING_SCOPE)
                self.assertEqual(json.loads(metadata[b"competition_submission_scope_status"].decode()), SUBMISSION_SCOPE)
                self.assertEqual(json.loads(metadata[b"r06_split_sha256"].decode()), split_sha)
                self.assertEqual(json.loads(metadata[b"scoring_arm"].decode()), arm)
                self.assertTrue(frame.model.astype(str).equals(dev.model.astype(str)))
                metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
                self.assertEqual(metrics["training_scope"], TRAINING_SCOPE)
                for fold, record in metrics["folds"].items():
                    self.assertEqual(record["cold_start_1v4_max_abs_diff"], 0.0, (unit, arm, fold))
                    self.assertLess(record["cold_start_vs_oof_max_abs_diff"], 1e-12, (unit, arm, fold))
        for root in (RUNS_ROOT, Path(__file__).resolve().parents[1] / "research/NTL-R06A/artifacts"):
            if root.exists():
                bad = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".pkl", ".pickle", ".joblib"}]
                self.assertEqual(bad, [])

    def test_stress_outputs_are_separate_from_clean_m7c0_artifacts(self) -> None:
        clean_dirs = [RUNS_ROOT / f"M7C0_{unit}_{arm}" for unit in ("byte", "char") for arm in ("C0", "C1", "C1n", "C2")]
        before = {str(root): self._file_snapshot(root) for root in clean_dirs}
        self.assertTrue(any(before.values()), "M7C-0 run artifacts must exist before stress-isolation check")
        self.assertTrue(STRESS_ROOT.exists())
        synthetic_rows = []
        for label in SIBLING_TRIPLES["claude_opus"]:
            for source in ("P1", "P2"):
                for row in range(50):
                    synthetic_rows.append({"id": f"{source}_{label}_{row}", "model": label, "text": "synthetic", "source": source})
        original = pd.DataFrame(synthetic_rows)
        design = noise_design(original, seed=601)
        clean = apply_noise_design(design, mechanism="sibling", flip_rate=0.0, flagged_weight=0.5)
        ten = apply_noise_design(design, mechanism="sibling", flip_rate=0.10, flagged_weight=0.5)
        twenty = apply_noise_design(design, mechanism="sibling", flip_rate=0.20, flagged_weight=0.5)
        ten_ids = set(ten.loc[ten.simulated_flip, "id"])
        twenty_ids = set(twenty.loc[twenty.simulated_flip, "id"])
        flagged_ids = set(original.loc[design["flagged_mask"], "id"])
        self.assertTrue(ten_ids.issubset(twenty_ids))
        self.assertTrue(twenty_ids.issubset(flagged_ids))
        self.assertEqual(int(clean.simulated_flip.sum()), 0)
        self.assertTrue(original.model.equals(pd.DataFrame(synthetic_rows).model))
        after = {str(root): self._file_snapshot(root) for root in clean_dirs}
        self.assertEqual(before, after, "stress design must not modify any clean M7C-0 run artifact")


if __name__ == "__main__":
    unittest.main()
