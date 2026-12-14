"""Pure offline tests for R06A LM feature math and shared-trunk adapters."""
from __future__ import annotations

from pathlib import Path
import inspect
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from whatsllm.schema import CANONICAL_LABELS, DataContractError, LABEL_TO_FAMILY
from whatsllm.experiments.r06a.m7b_uid_features import (
    FEATURE_NAMES_30,
    FEATURE_NAMES_60,
    dual_lm_feature_names,
    iter_disjoint_target_windows,
    single_lm_feature_names,
    summarize_token_statistics,
    token_surprisal_rank_entropy,
    token_surprisal_rank_entropy_torch,
    training_fold_median_impute,
    truncate_utf8_codepoint_prefix,
)
from whatsllm.experiments.r06a.m7c1_shared_trunk import (
    SharedTrunkValueAdapter,
    family_contrast_basis,
    serial_shared_condition_outputs,
)
from whatsllm.experiments.r06a.modal_r06a_lm import (
    B03_STRESS_CLASSIFIER_OPTIONS,
    DOWNLOAD_MANIFEST_PATH,
    MODAL_FUNCTION_OPTIONS,
    UPLOAD_RELATIVE_PATHS,
    _b03_volume_tokenizer_specs,
    _build_b03_stress_pipeline,
    _predict_proba_ordered,
    _run_b03_stress_control_remote,
    _write_local_artifact_bundle,
    dry_run_manifest,
    validate_r06a_upload_whitelist,
)


class M7BFeatureMathTests(unittest.TestCase):
    def test_exact_feature_names_and_registered_widths(self) -> None:
        native_29 = (
            "surprisal_mean",
            "surprisal_sd",
            "surprisal_skewness",
            "surprisal_q10",
            "surprisal_q25",
            "surprisal_q50",
            "surprisal_q90",
            "surprisal_q95",
            "log_rank_mean",
            "log_rank_sd",
            "log_rank_q50",
            "log_rank_q90",
            "log_rank_share_le_10",
            "entropy_mean",
            "entropy_sd",
            "entropy_q10",
            "entropy_q50",
            "entropy_q90",
            "abs_diff_surprisal_mean",
            "abs_diff_surprisal_sd",
            "abs_diff_surprisal_q50",
            "abs_diff_surprisal_q90",
            "abs_diff_surprisal_q95",
            "window_var_8_mean",
            "window_var_8_q90",
            "window_var_16_mean",
            "window_var_16_q90",
            "surprisal_lag1_corr",
            "burstiness",
        )
        expected_single = (*native_29, "byte_normalized_nll")
        expected_dual = (
            *(f"smollm2_{name}" for name in native_29),
            *(f"qwen3_{name}" for name in native_29),
            "smollm2_byte_normalized_nll",
            "qwen3_minus_smollm2_byte_normalized_nll",
        )
        self.assertEqual(len(single_lm_feature_names()), 30)
        self.assertEqual(len(single_lm_feature_names()) - 1, 29)
        self.assertEqual(len(FEATURE_NAMES_30), 30)
        self.assertEqual(len(dual_lm_feature_names()), 60)
        self.assertEqual(len(dual_lm_feature_names()) - 2, 58)
        self.assertEqual(len(FEATURE_NAMES_60), 60)
        self.assertEqual(len(set(FEATURE_NAMES_30)), 30)
        self.assertEqual(len(set(FEATURE_NAMES_60)), 60)
        self.assertEqual(single_lm_feature_names(), expected_single)
        self.assertEqual(FEATURE_NAMES_30, expected_single)
        self.assertEqual(dual_lm_feature_names(), expected_dual)
        self.assertEqual(FEATURE_NAMES_60, expected_dual)
        self.assertEqual(FEATURE_NAMES_30[:8], tuple(f"surprisal_{name}" for name in (
            "mean", "sd", "skewness", "q10", "q25", "q50", "q90", "q95"
        )))
        self.assertIn("log_rank_share_le_10", FEATURE_NAMES_30)
        self.assertIn("window_var_8_q90", FEATURE_NAMES_30)
        self.assertIn("window_var_16_mean", FEATURE_NAMES_30)
        self.assertEqual(FEATURE_NAMES_30[-1], "byte_normalized_nll")
        self.assertEqual(FEATURE_NAMES_60[-2:], (
            "smollm2_byte_normalized_nll",
            "qwen3_minus_smollm2_byte_normalized_nll",
        ))

    def test_surprisal_rank_entropy_use_exact_registered_formulas(self) -> None:
        logits = np.asarray(
            [
                [2.0, 1.0, 0.0, -1.0],
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 2.0, 1.0],
            ],
            dtype=np.float32,
        )
        targets = np.asarray([0, 2, 3], dtype=np.int64)
        stats = token_surprisal_rank_entropy(logits, targets)
        shifted = logits - logits.max(axis=1, keepdims=True)
        log_z = np.log(np.exp(shifted).sum(axis=1)) + logits.max(axis=1)
        expected_surprisal = log_z - logits[np.arange(3), targets]
        expected_rank = np.asarray([1, 1, 3], dtype=np.int64)
        probabilities = np.exp(logits - log_z[:, None])
        expected_entropy = log_z - np.sum(probabilities * logits, axis=1)
        np.testing.assert_allclose(stats.surprisal, expected_surprisal, atol=1e-6, rtol=0)
        np.testing.assert_array_equal(stats.rank, expected_rank)
        np.testing.assert_allclose(stats.entropy, expected_entropy, atol=1e-6, rtol=0)

    def test_torch_surprisal_rank_entropy_matches_numpy_with_float32_ties(self) -> None:
        import torch

        generator = torch.Generator(device="cpu").manual_seed(26061210)
        logits = torch.randn((13, 37), generator=generator, dtype=torch.float32)
        logits[1, 2] = logits[1, 3]
        logits[6, 4:9] = logits[6, 4]
        targets = torch.randint(0, logits.shape[1], (logits.shape[0],), generator=generator)
        targets[1] = 2
        targets[6] = 4

        expected = token_surprisal_rank_entropy(logits.numpy(), targets.numpy())
        actual = token_surprisal_rank_entropy_torch(logits, targets)

        self.assertEqual(actual.surprisal.dtype, torch.float32)
        self.assertEqual(actual.rank.dtype, torch.int64)
        self.assertEqual(actual.entropy.dtype, torch.float32)
        np.testing.assert_allclose(actual.surprisal.numpy(), expected.surprisal, atol=1e-5, rtol=0)
        np.testing.assert_array_equal(actual.rank.numpy(), expected.rank)
        np.testing.assert_allclose(actual.entropy.numpy(), expected.entropy, atol=1e-5, rtol=0)

    def test_token_summary_variance_burstiness_correlation_and_byte_nll(self) -> None:
        surprisal = np.asarray([1.0, 2.0, 4.0, 8.0])
        ranks = np.asarray([1, 10, 11, 2])
        entropy = np.asarray([0.1, 0.2, 0.3, 0.4])
        result = summarize_token_statistics(surprisal, ranks, entropy, utf8_bytes=8)
        self.assertEqual(len(result), 30)
        self.assertAlmostEqual(result["surprisal_mean"], np.mean(surprisal))
        self.assertAlmostEqual(result["surprisal_sd"], np.std(surprisal, ddof=0))
        self.assertAlmostEqual(result["surprisal_q25"], np.quantile(surprisal, 0.25))
        self.assertAlmostEqual(result["log_rank_share_le_10"], 0.75)
        self.assertAlmostEqual(result["entropy_q90"], np.quantile(entropy, 0.9))
        differences = np.abs(np.diff(surprisal))
        self.assertAlmostEqual(result["abs_diff_surprisal_mean"], np.mean(differences))
        self.assertAlmostEqual(result["abs_diff_surprisal_sd"], np.std(differences, ddof=0))
        self.assertAlmostEqual(result["window_var_8_mean"], np.var(surprisal, ddof=0))
        self.assertAlmostEqual(result["window_var_8_q90"], np.var(surprisal, ddof=0))
        self.assertAlmostEqual(result["window_var_16_mean"], np.var(surprisal, ddof=0))
        self.assertAlmostEqual(result["surprisal_lag1_corr"], np.corrcoef(surprisal[:-1], surprisal[1:])[0, 1])
        expected_burst = (np.std(differences, ddof=0) - np.mean(differences)) / (
            np.std(differences, ddof=0) + np.mean(differences) + 1e-8
        )
        self.assertAlmostEqual(result["burstiness"], expected_burst)
        self.assertAlmostEqual(result["byte_normalized_nll"], np.sum(surprisal) / 8)

    def test_empty_row_values_are_imputed_from_training_fold_only(self) -> None:
        empty = summarize_token_statistics([], [], [], utf8_bytes=0)
        self.assertTrue(all(np.isnan(value) for value in empty.values()))
        train = np.asarray([[1.0, np.nan], [3.0, np.nan], [np.nan, np.nan]])
        validation = np.asarray([[np.nan, 99.0]])
        filled_train, filled_validation, medians = training_fold_median_impute(train, validation)
        np.testing.assert_allclose(medians, [2.0, 0.0])
        np.testing.assert_allclose(filled_train, [[1.0, 0.0], [3.0, 0.0], [2.0, 0.0]])
        np.testing.assert_allclose(filled_validation, [[2.0, 99.0]])

    def test_sliding_target_windows_score_each_text_token_once(self) -> None:
        tokens = list(range(10))
        windows = list(iter_disjoint_target_windows(tokens, start_token_id=99, max_ctx=4))
        targets = np.concatenate([entry[1] for entry in windows])
        np.testing.assert_array_equal(targets, np.asarray(tokens))
        self.assertEqual(len(targets), len(set(targets.tolist())))
        np.testing.assert_array_equal(windows[0][0], np.asarray([99, 0, 1, 2]))
        np.testing.assert_array_equal(windows[0][2], np.asarray([0, 1, 2, 3]))
        np.testing.assert_array_equal(windows[1][0], np.asarray([3, 4, 5, 6]))
        self.assertTrue(all(len(input_ids) <= 4 for input_ids, _, _ in windows))

    def test_utf8_prefix_never_splits_multibyte_codepoint(self) -> None:
        value = "a" * 127 + "é" + "中文"
        prefix = truncate_utf8_codepoint_prefix(value, 128)
        encoded = prefix.encode("utf-8")
        self.assertLessEqual(len(encoded), 128)
        self.assertEqual(encoded.decode("utf-8"), prefix)
        self.assertEqual(prefix, "a" * 127)
        exact = "a" * 126 + "é"
        self.assertEqual(len(truncate_utf8_codepoint_prefix(exact, 128).encode("utf-8")), 128)


class M7C1AdapterTests(unittest.TestCase):
    def test_orthonormal_family_contrast_has_zero_family_sum(self) -> None:
        basis = family_contrast_basis(4)
        np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12, rtol=0)
        np.testing.assert_allclose(basis.sum(axis=0), np.zeros(3), atol=1e-12, rtol=0)
        adapter = SharedTrunkValueAdapter(in_features=7, out_features=5, rank=4)
        self.assertEqual(adapter.family_sum_max_abs(), 0.0)
        self.assertTrue(np.allclose(adapter.family_means.detach().cpu().numpy(), 0.0))
        self.assertTrue(all(np.allclose(p.detach().cpu().numpy(), 0.0) for p in adapter.contrast_parameters))
        expected = 4 * (7 + 18 * 5)
        self.assertEqual(adapter.trainable_parameter_count(), expected)
        with __import__("torch").no_grad():
            adapter.family_means.normal_(0, 0.1)
            for parameter in adapter.contrast_parameters:
                parameter.normal_(0, 0.1)
        self.assertLess(adapter.family_sum_max_abs(), 1e-6)
        hidden = __import__("torch").ones((2, 3, 7), dtype=__import__("torch").float32)
        delta = adapter.delta_for_batch(hidden, [0, 17])
        self.assertEqual(tuple(delta.shape), (2, 3, 5))

    def test_synthetic_two_layer_serial_and_shared_paths_match_for_18_conditions(self) -> None:
        import torch

        torch.manual_seed(23)
        trunk_layer = torch.nn.Linear(3, 4)
        final_layer = torch.nn.Linear(4, 4)
        conditions = tuple(f"condition_{i}" for i in range(18))
        families = tuple(f"family_{i // 3}" for i in range(18))
        adapter = SharedTrunkValueAdapter(
            conditions=conditions,
            families=families,
            in_features=4,
            out_features=4,
            rank=2,
        )
        with torch.no_grad():
            adapter.family_means.normal_(0, 0.1)
            for parameter in adapter.contrast_parameters:
                parameter.normal_(0, 0.1)

        def trunk(values):
            return torch.tanh(trunk_layer(values))

        def final(hidden, condition):
            index = int(condition.rsplit("_", 1)[1])
            adapted = adapter.delta_for_batch(hidden.unsqueeze(1), index).squeeze(1)
            return final_layer(hidden) + adapted

        inputs = torch.randn(3, 3)
        serial, shared = serial_shared_condition_outputs(trunk, final, inputs, conditions)
        for expected, actual in zip(serial, shared):
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
        maximum = max(float((a - b).abs().max().detach()) for a, b in zip(serial, shared))
        self.assertLess(maximum, 1e-5)


class UploadAndModalContractTests(unittest.TestCase):
    def test_predict_proba_ordering_accepts_sparse_validation_matrix(self) -> None:
        from scipy.sparse import csr_matrix

        class TinyModel:
            classes_ = ("second", "first")

            def predict_proba(self, matrix):
                self.assert_sparse = matrix
                return np.asarray([[0.2, 0.8], [0.9, 0.1]], dtype=np.float64)

        matrix = csr_matrix([[1.0, 0.0], [0.0, 1.0]])
        model = TinyModel()
        actual = _predict_proba_ordered(model, matrix, ("first", "second"))
        np.testing.assert_allclose(actual, [[0.8, 0.2], [0.1, 0.9]])
        self.assertIs(model.assert_sparse, matrix)

    def test_b03_summary_is_returned_and_written_to_allowed_artifact_root(self) -> None:
        source_path = SOURCE / "whatsllm/experiments/r06a/modal_r06a_lm.py"
        source = source_path.read_text(encoding="utf-8")
        self.assertIn(
            '"research/NTL-R06A/artifacts/stress_b03_control_summary.json": "research/NTL-R06A/artifacts/stress_b03_control_summary.json"',
            source,
        )
        self.assertIn(
            'stress_result["local_files_written"] = _write_local_artifact_bundle(stress_result)',
            source,
        )
        self.assertIn('Path("research/NTL-R06A/artifacts")', inspect.getsource(_write_local_artifact_bundle))

    def test_model_manifest_is_track_specific_and_finalizer_refreshes_cache_first(self) -> None:
        expected_path = "/vol/models/r06a_lm_download_manifest.json"
        self.assertEqual(DOWNLOAD_MANIFEST_PATH.as_posix(), expected_path)
        self.assertEqual(dry_run_manifest()["model_download_manifest_path"], expected_path)

        source_path = SOURCE / "whatsllm/experiments/r06a/modal_r06a_lm.py"
        source = source_path.read_text(encoding="utf-8")
        branch_start = source.index("        if finalize_from_volume:")
        branch_end = source.index("        else:\n            if run_m7b", branch_start)
        finalize_branch = source[branch_start:branch_end]
        self.assertLess(
            finalize_branch.index("cache_r06a_lms.remote()"),
            finalize_branch.index("finalize_m7b_and_m7c1_from_volume_cpu.remote()"),
        )

    def test_forbidden_upload_paths_are_rejected(self) -> None:
        forbidden = (
            "train.csv",
            "dev_holdout.parquet",
            "lockbox_ids.csv",
            "remote_gpu.json",
            ".modal.toml",
            ".env",
            "secrets.json",
            "prompt_bank.json",
        )
        for name in forbidden:
            with self.subTest(name=name):
                with self.assertRaises(DataContractError):
                    validate_r06a_upload_whitelist([Path(name)])

    def test_unapproved_non_sensitive_path_is_rejected(self) -> None:
        with self.assertRaises(DataContractError):
            validate_r06a_upload_whitelist(["data/curated/not-approved.parquet"])

    def test_modal_function_configuration_releases_every_container(self) -> None:
        self.assertEqual(set(MODAL_FUNCTION_OPTIONS), {
            "cache_r06a_lms",
            "run_m7b_extract_a10",
            "run_m7c1_pilot_a10",
            "run_b03_stress_control_cpu",
            "finalize_m7b_and_m7c1_from_volume_cpu",
        })
        for name, options in MODAL_FUNCTION_OPTIONS.items():
            with self.subTest(name=name):
                self.assertTrue(options["single_use_containers"])
                self.assertEqual(options["min_containers"], 0)
                self.assertEqual(options["scaledown_window"], 2)
                self.assertEqual(options["max_containers"], 1)
        self.assertEqual(len(UPLOAD_RELATIVE_PATHS), 6)
        self.assertEqual(MODAL_FUNCTION_OPTIONS["run_m7b_extract_a10"]["gpu"], "A10")
        self.assertEqual(MODAL_FUNCTION_OPTIONS["run_m7c1_pilot_a10"]["timeout"], 2400)
        finalizer = MODAL_FUNCTION_OPTIONS["finalize_m7b_and_m7c1_from_volume_cpu"]
        self.assertEqual(finalizer["timeout"], 600)
        self.assertEqual(finalizer["cpu"], 4.0)
        self.assertTrue(finalizer["single_use_containers"])
        self.assertEqual(finalizer["min_containers"], 0)
        self.assertEqual(finalizer["scaledown_window"], 2)

    def test_b03_stress_pipeline_is_inline_and_uses_pinned_volume_tokenizers(self) -> None:
        pipeline = _build_b03_stress_pipeline()
        self.assertNotIn("protocol_config", inspect.getsource(_build_b03_stress_pipeline))
        self.assertNotIn("protocol_config", inspect.getsource(_run_b03_stress_control_remote))
        self.assertTrue(pipeline.include_char)
        self.assertTrue(pipeline.include_word)
        self.assertTrue(pipeline.include_raw_length)
        self.assertTrue(pipeline.include_normalized_style)
        self.assertTrue(pipeline.include_cross_tokenizer)
        self.assertEqual(pipeline.char_vectorizer.ngram_range, (2, 5))
        self.assertEqual(pipeline.char_vectorizer.max_features, 80000)
        self.assertEqual(pipeline.char_vectorizer.min_df, 2)
        self.assertEqual(pipeline.word_vectorizer.ngram_range, (1, 2))
        self.assertEqual(pipeline.word_vectorizer.max_features, 40000)
        self.assertEqual(pipeline.word_vectorizer.min_df, 2)
        specs = _b03_volume_tokenizer_specs()
        self.assertEqual([spec.path for spec in specs], [
            "/vol/models/modernbert-base/tokenizer.json",
            "/vol/models/qwen3-8b-base-tokenizer/tokenizer.json",
        ])
        self.assertEqual(specs[0].sha256, "9fd55248d51d33976b324fc11592e28071da7d41e0e9401dfb7082e30574b7b1")
        self.assertEqual(specs[1].sha256, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539")
        self.assertEqual(B03_STRESS_CLASSIFIER_OPTIONS, {"C": 1.5, "max_iter": 1000, "class_weight": "balanced"})


if __name__ == "__main__":
    unittest.main()
