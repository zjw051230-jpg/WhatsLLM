"""Fast offline contract tests for the R06A E1 encoder Modal runner.

These tests exercise metadata, class-mass, whitelist, and cold-start logic only.
They never invoke Modal, download a model, or start a training loop.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from whatsllm.experiments.r06a import modal_r06a_explore_encoders as runner
from whatsllm.schema import CANONICAL_LABELS


class R06AExploreEncoderTests(unittest.TestCase):
    def test_upload_whitelist_rejects_forbidden_and_unapproved_paths(self) -> None:
        rejected = (
            "reproduction/data/official/train.csv",
            "data/holdout/prompts.parquet",
            "data/lockbox/prompts.parquet",
            "credentials/secret.txt",
            "config/.env",
            "config/.modal.toml",
            "data/prompt_bank.json",
            "research/remote_gpu/cache.parquet",
            "data/curated/not-approved.parquet",
        )
        for path in rejected:
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    runner.validate_e1_upload_whitelist([path])

    def test_h4_class_mass_is_uniform_with_exact_2_to_1_and_half_p2_weight(self) -> None:
        labels: list[str] = []
        external: list[bool] = []
        incomplete: list[bool] = []
        for label in CANONICAL_LABELS:
            # Four official, two P1, and two P2 examples in every class.
            labels.extend([label] * 8)
            external.extend([False] * 4 + [True] * 4)
            incomplete.extend([False] * 6 + [True] * 2)

        weights = runner.compute_h4_confidence_class_mass_weights(
            labels,
            external,
            incomplete,
            incomplete_relative_weight=0.5,
            official_to_external_mass_ratio=2.0,
        )
        label_array = np.asarray(labels, dtype=object)
        external_array = np.asarray(external, dtype=bool)
        p2_array = np.asarray(incomplete, dtype=bool)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=12)
        target_class_mass = len(labels) / len(CANONICAL_LABELS)
        class_masses = []
        for label in CANONICAL_LABELS:
            class_mask = label_array == label
            official_mass = float(weights[class_mask & ~external_array].sum(dtype=np.float64))
            external_mass = float(weights[class_mask & external_array].sum(dtype=np.float64))
            p1_weights = weights[class_mask & external_array & ~p2_array]
            p2_weights = weights[class_mask & external_array & p2_array]
            class_masses.append(official_mass + external_mass)
            self.assertAlmostEqual(official_mass / external_mass, 2.0, places=12)
            self.assertAlmostEqual(float(p2_weights[0] / p1_weights[0]), 0.5, places=12)
        self.assertTrue(np.allclose(class_masses, target_class_mass, rtol=0.0, atol=1e-12))

    def test_h4_single_external_pool_gets_uniform_relative_weights(self) -> None:
        labels: list[str] = []
        external: list[bool] = []
        incomplete: list[bool] = []
        for label in CANONICAL_LABELS:
            labels.extend([label] * 5)
            external.extend([False, False, False, True, True])
            # Alternate classes with only P1 or only P2 external rows.
            only_p2 = CANONICAL_LABELS.index(label) % 2 == 0
            incomplete.extend([False, False, False, only_p2, only_p2])
        weights = runner.compute_h4_confidence_class_mass_weights(labels, external, incomplete)
        labels_array = np.asarray(labels, dtype=object)
        external_array = np.asarray(external, dtype=bool)
        for label in CANONICAL_LABELS:
            ext_weights = weights[(labels_array == label) & external_array]
            self.assertTrue(np.allclose(ext_weights, ext_weights[0], rtol=0.0, atol=1e-12))

    def test_modal_functions_use_single_use_instant_release_resources(self) -> None:
        expected_release = {
            "single_use_containers": True,
            "min_containers": 0,
            "scaledown_window": 2,
            "max_containers": 1,
        }
        self.assertEqual(runner.RELEASE_CONFIG, expected_release)
        self.assertEqual(
            runner.CACHE_FUNCTION_OPTIONS,
            {"cpu": 2.0, "memory": 8192, "timeout": 900, **expected_release},
        )
        self.assertEqual(
            runner.GPU_FUNCTION_OPTIONS,
            {"gpu": "L40S", "cpu": 4.0, "memory": 24576, "timeout": 2400, **expected_release},
        )
        for options in runner.MODAL_FUNCTION_OPTIONS.values():
            self.assertTrue(options["single_use_containers"])
            self.assertEqual(options["min_containers"], 0)

    def test_cold_start_contract_gates_bf16_reload_and_fp32_batch_invariance(self) -> None:
        fold_evidence = {}
        for fold in range(5):
            fold_evidence[fold] = {
                "checkpoint_integrity_passed": True,
                "reload_vs_oof_bf16_max_abs_diff": 0.001,
                "reload_vs_oof_bf16_label_mismatch_rate": 0.0,
                # CUDA BF16 batch-size differences are visible but not gated.
                "batch1_vs_batch4_bf16_max_abs_diff": 0.2 if fold == 0 else None,
                "batch1_vs_batch4_fp32_max_abs_diff": 0.00005 if fold == 0 else None,
                "batch1_vs_batch4_fp32_label_mismatch_rate": 0.0 if fold == 0 else None,
                "fp32_batch4_vs_reloaded_batch4_max_abs_diff": 0.000005 if fold == 0 else None,
                "fp32_batch4_vs_reloaded_batch4_label_mismatch_rate": 0.0 if fold == 0 else None,
            }
        result = runner.validate_cold_start_parity_contract(fold_evidence)
        self.assertTrue(result["passed"])
        self.assertFalse(result["bf16_batch1_vs_batch4_is_gating"])

        fold_evidence[0]["batch1_vs_batch4_fp32_max_abs_diff"] = 1e-4
        self.assertFalse(runner.validate_cold_start_parity_contract(fold_evidence)["passed"])
        fold_evidence[0]["batch1_vs_batch4_fp32_max_abs_diff"] = 0.0
        fold_evidence[3]["reload_vs_oof_bf16_label_mismatch_rate"] = 0.01
        self.assertFalse(runner.validate_cold_start_parity_contract(fold_evidence)["passed"])

    def test_dry_run_manifest_passes_without_starting_modal(self) -> None:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PROJECT_ROOT / "src")
        completed = subprocess.run(
            [sys.executable, "-m", "whatsllm.experiments.r06a.modal_r06a_explore_encoders", "--dry-run-manifest"],
            cwd=PROJECT_ROOT,
            env=env,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        manifest = json.loads(completed.stdout)
        self.assertEqual(manifest["app"], "whatsllm-r06a-explore-e1-l40s")
        self.assertEqual(manifest["projection_preflight"]["rows"], 900)
        self.assertEqual(manifest["projection_preflight"]["prompts"], 50)
        self.assertTrue(manifest["no_local_model_load_or_training"])

    def test_analyze_compact_probability_columns_match_metrics_contract(self) -> None:
        import pandas as pd
        from whatsllm.metrics import evaluate_predictions

        rows = []
        for idx, label in enumerate(CANONICAL_LABELS):
            rows.append({"id": f"id_{idx}", "prompt_id": f"p_{idx % 3}", "model": label})
        truth = pd.DataFrame(rows)
        pred = truth[["id", "model"]].copy()
        probs = np.eye(len(CANONICAL_LABELS), dtype=np.float64)
        prob_df = pd.DataFrame(probs, columns=list(CANONICAL_LABELS))
        prob_df.insert(0, "id", truth["id"].tolist())
        metrics = evaluate_predictions(truth, pred, prob_df)
        self.assertAlmostEqual(float(metrics["balanced_accuracy_18"]), 1.0, places=12)
        self.assertLess(float(metrics["multi_class_log_loss"]), 1e-6)


if __name__ == "__main__":
    unittest.main()
