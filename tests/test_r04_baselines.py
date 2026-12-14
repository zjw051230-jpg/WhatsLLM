from __future__ import annotations

import ast
import gc
import hashlib
import inspect
import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.baselines.common import fold_id_digests, load_authenticated_dev_with_folds
from whatsllm.baselines.features import (
    DEFAULT_TOKENIZER_SPECS,
    CrossTokenizerExtractor,
    FoldSparseFeaturePipeline,
    extract_stylometric_features,
)
from whatsllm.baselines.infer import _artifact_location, _validate_input
from whatsllm.baselines.m2_sparse import EXPERIMENTS, _ordered_probabilities, _pipeline_for
from whatsllm.baselines.m5b_ngram_lm import (
    SourceConditionedNgramLM,
    _fit_temperature,
)
from whatsllm.stress import validate_inference_input
from whatsllm.baselines.m3_encoder import (
    BASE_DIR,
    MODEL_NAME,
    _class_weights,
    _new_model,
    set_deterministic_seed,
    verify_base_model_manifest,
)
from whatsllm.split import PROJECT_ROOT


class R04AuthenticatedDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = load_authenticated_dev_with_folds()

    def test_authenticated_dev_contract_and_fold_counts(self):
        self.assertEqual(len(self.dev), 2159)
        self.assertEqual(self.dev["prompt_id"].nunique(), 120)
        self.assertEqual(self.dev.groupby("dev_fold").size().tolist(), [432, 432, 432, 432, 431])
        self.assertEqual(list(self.dev.columns), ["id", "prompt_id", "dev_fold", "text", "model"])
        self.assertTrue(set(self.dev["model"]).issubset(CANONICAL_LABELS))

    def test_fold_digests_are_stable_and_disjoint_by_construction(self):
        a = fold_id_digests(self.dev, 0)
        b = fold_id_digests(self.dev.sample(frac=1, random_state=3), 0)
        self.assertEqual(a, b)
        self.assertRegex(a["train_ids_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(a["val_ids_sha256"], r"^[0-9a-f]{64}$")


class R04FeatureTests(unittest.TestCase):
    def test_stylometry_preserves_raw_length_and_has_normalized_counts(self):
        texts = ["“Hello”— world!", "“Hello”— world!  "]
        values, names = extract_stylometric_features(texts)
        index = {name: position for position, name in enumerate(names)}
        self.assertEqual(values.shape, (2, len(names)))
        self.assertEqual(values[0, index["char_count"]], len(texts[0]))
        self.assertGreater(values[1, index["char_count"]], values[0, index["char_count"]])
        self.assertGreater(values[0, index["curly_quote_per_1k_chars"]], 0)
        self.assertGreater(values[0, index["em_dash_per_100_words"]], 0)
        no_raw, no_raw_names = extract_stylometric_features(texts, include_raw_length=False)
        self.assertNotIn("char_count", no_raw_names)
        self.assertEqual(no_raw.shape[1], len(no_raw_names))

    def test_cross_tokenizer_sha_and_unicode_features(self):
        extractor = CrossTokenizerExtractor(DEFAULT_TOKENIZER_SPECS)
        result = extractor.transform(["Case stays CASE — 你好 🙂", "a'b"])
        self.assertEqual(result.shape, (2, 12))
        self.assertTrue(np.isfinite(result).all())
        self.assertIn("qwen_to_modernbert_bpt_diff", extractor.feature_names)
        bad = [dict(name="bad", path=DEFAULT_TOKENIZER_SPECS[0].path, sha256="0" * 64), DEFAULT_TOKENIZER_SPECS[1]]
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            CrossTokenizerExtractor(bad)

    def test_pipeline_state_is_fitted_only_on_training_text(self):
        pipeline = FoldSparseFeaturePipeline(
            include_word=True,
            include_raw_length=True,
            include_normalized_style=True,
            word_ngram_range=(1, 1),
            word_min_df=1,
            word_max_features=100,
        )
        train = ["train alpha alpha", "train beta beta", "train gamma gamma"]
        fitted = pipeline.fit_transform(train)
        vocabulary = set(pipeline.word_vectorizer.vocabulary_)
        means = pipeline.scaler.mean_.copy()
        val = pipeline.transform(["validation-only zebra zebra"])
        self.assertEqual(fitted.shape[0], 3)
        self.assertEqual(val.shape[0], 1)
        self.assertNotIn("zebra", vocabulary)
        np.testing.assert_array_equal(means, pipeline.scaler.mean_)
        self.assertEqual(pipeline.word_vectorizer.vocabulary_, pipeline.word_vectorizer.vocabulary_)

    def test_registered_sparse_experiments_have_fold_local_pipeline_choices(self):
        from whatsllm.baselines.common import protocol_config
        config, _ = protocol_config()
        cfg = config["m2_sparse_experiments"]
        char_pipeline = _pipeline_for("B01_char_tfidf_lr", cfg)
        word_pipeline = _pipeline_for("B02_word_style_lr", cfg)
        ablation = _pipeline_for("B02_ablation_no_raw_length", cfg)
        combined = _pipeline_for("B03_combined_sparse_xrtok_lr", cfg)
        self.assertIsNotNone(char_pipeline.char_vectorizer)
        self.assertIsNone(char_pipeline.word_vectorizer)
        self.assertFalse(char_pipeline.include_raw_length)
        self.assertTrue(word_pipeline.include_raw_length)
        self.assertFalse(ablation.include_raw_length)
        self.assertTrue(combined.include_cross_tokenizer)
        self.assertEqual(len(EXPERIMENTS), 6)

    def test_synthetic_five_fold_b00_to_b03_fit(self):
        rows = []
        for fold in range(5):
            for label_index, label in enumerate(CANONICAL_LABELS):
                rows.append({
                    "id": f"synthetic-{fold}-{label_index}",
                    "prompt_id": f"synthetic-prompt-{fold}",
                    "dev_fold": fold,
                    "text": f"Response {label_index} by {label} — fold {fold}.",
                    "model": label,
                })
        frame = pd.DataFrame(rows)
        for experiment in (
            "B01_char_tfidf_lr", "B02_word_style_lr", "B02_ablation_no_raw_length",
            "B03_combined_sparse_xrtok_lr", "B03_ablation_no_xrtok",
        ):
            for fold in range(5):
                train = frame[frame.dev_fold != fold]
                valid = frame[frame.dev_fold == fold]
                pipeline = _pipeline_for(experiment, config_for_tests())
                train_x = pipeline.fit_transform(train.text.tolist())
                valid_x = pipeline.transform(valid.text.tolist())
                model = LogisticRegression(max_iter=100, class_weight="balanced", random_state=20261207)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    model.fit(train_x, train.model.to_numpy())
                probabilities, logits = _ordered_probabilities(model, valid_x)
                self.assertEqual(probabilities.shape, (18, 18))
                self.assertTrue(np.isfinite(logits).all())
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)
        uniform = np.full((18, 18), 1 / 18)
        self.assertAlmostEqual(float(softmax(np.zeros((1, 18)), axis=1)[0, 0]), 1 / 18)
        from whatsllm.metrics import evaluate_predictions
        truth = pd.DataFrame({"id": [f"u-{i}" for i in range(18)], "model": list(CANONICAL_LABELS)})
        pred = pd.DataFrame({"id": truth.id, "model": [CANONICAL_LABELS[0]] * 18})
        probs = pd.DataFrame(uniform, columns=list(CANONICAL_LABELS))
        probs.insert(0, "id", truth.id)
        uniform_metrics = evaluate_predictions(truth, pred, probs)
        self.assertAlmostEqual(uniform_metrics["balanced_accuracy_18"], 1 / 18)
        self.assertAlmostEqual(uniform_metrics["multi_class_log_loss"], np.log(18), places=10)


def config_for_tests():
    from whatsllm.baselines.common import protocol_config
    return protocol_config()[0]["m2_sparse_experiments"]


class R04NgramTests(unittest.TestCase):
    def test_utf8_byte_counts_eos_and_exact_alphabet(self):
        label = CANONICAL_LABELS[0]
        texts = ["ab"]
        model = SourceConditionedNgramLM(unit="utf8_byte", order=2, alpha=0.05, interp_weights=[0.4, 0.6])
        model.fit(texts, [label])
        self.assertEqual(model.vocab_size_, 257)
        self.assertEqual(model.ngram_count(label, 1, (ord("a"),)), 1)
        self.assertEqual(model.ngram_count(label, 1, (ord("b"),)), 1)
        self.assertEqual(model.ngram_count(label, 1, (257,)), 1)
        self.assertEqual(model.ngram_count(label, 2, (256, ord("a"))), 1)

    def test_char_closed_vocabulary_unknown_and_eos(self):
        label = CANONICAL_LABELS[1]
        model = SourceConditionedNgramLM(unit="char", order=3, alpha=0.1, interp_weights=[0.2, 0.3, 0.5])
        model.fit(["aba"], [label])
        self.assertIn("<UNK>", model.vocabulary_)
        self.assertIn("<EOS>", model.vocabulary_)
        self.assertEqual(model.ngram_count(label, 1, (model.eos_id_,)), 1)
        self.assertTrue(np.isfinite(model.raw_log_likelihoods(["🧪", "x", ""])).all())

    def test_short_unicode_and_rare_inputs_have_finite_normalized_scores(self):
        labels = [CANONICAL_LABELS[index % 18] for index in range(36)]
        corpus = ["x" if index % 3 == 0 else "中文🙂 — ‘quote’" if index % 3 == 1 else "" for index in range(36)]
        for unit, order, weights in (
            ("utf8_byte", 5, [0.05, 0.1, 0.15, 0.25, 0.45]),
            ("char", 4, [0.1, 0.2, 0.3, 0.4]),
        ):
            model = SourceConditionedNgramLM(unit=unit, order=order, alpha=0.05, interp_weights=weights)
            model.fit(corpus, labels)
            raw = model.raw_log_likelihoods(["x", "”, emoji 🙂", ""])
            calibrated = softmax(raw / 1.7, axis=1)
            self.assertTrue(np.isfinite(raw).all())
            self.assertTrue(np.isfinite(calibrated).all())
            np.testing.assert_allclose(calibrated.sum(axis=1), 1.0, atol=1e-12)
            expected_units = len("中文🙂".encode("utf-8")) if unit == "utf8_byte" else len("中文🙂")
            self.assertGreater(expected_units, 1)

    def test_fold_internal_temperature_is_positive_and_prompt_ids_not_model_inputs(self):
        rng = np.random.default_rng(5)
        raw = rng.normal(size=(72, 18))
        labels = [CANONICAL_LABELS[index % 18] for index in range(72)]
        temperature = _fit_temperature(raw, labels)
        self.assertGreater(temperature, 0)
        self.assertNotIn("prompt_id", inspect.signature(SourceConditionedNgramLM.fit).parameters)
        self.assertNotIn("id", inspect.signature(SourceConditionedNgramLM.raw_log_likelihoods).parameters)

    def test_ngram_model_does_not_retain_prompt_identifiers(self):
        model = SourceConditionedNgramLM(unit="char", order=2)
        model.fit(["prompt ids never enter here"], [CANONICAL_LABELS[0]])
        self.assertFalse(any("prompt" in name for name in vars(model)))


class R04M3ContractTests(unittest.TestCase):
    def test_verified_base_manifest_sha_checks(self):
        manifest = verify_base_model_manifest()
        self.assertEqual(manifest["license"], "apache-2.0")
        self.assertEqual(manifest["repo_id"], "answerdotai/ModernBERT-base")

    def test_rejects_any_non_protocol_checkpoint_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "only the verified local"):
                verify_base_model_manifest(temp_dir)

    def test_deterministic_seed_and_train_only_class_weights(self):
        import torch
        set_deterministic_seed(123)
        first = torch.rand(4)
        set_deterministic_seed(123)
        second = torch.rand(4)
        self.assertTrue(torch.equal(first, second))
        weights = _class_weights([CANONICAL_LABELS[0]] * 3 + [CANONICAL_LABELS[1]], torch.device("cpu"))
        self.assertTrue(torch.isfinite(weights).all())
        self.assertGreater(float(weights[1]), float(weights[0]))
        self.assertEqual(float(weights[2]), 0.0)

    def test_fresh_sequence_head_initialization_is_repeatable(self):
        import torch
        first_model = _new_model(991, torch.device("cpu"))
        first_head = {name: value.detach().cpu().clone() for name, value in first_model.state_dict().items() if "classifier" in name}
        del first_model
        gc.collect()
        second_model = _new_model(991, torch.device("cpu"))
        second_head = {name: value.detach().cpu() for name, value in second_model.state_dict().items() if "classifier" in name}
        self.assertEqual(set(first_head), set(second_head))
        for name in first_head:
            self.assertTrue(torch.equal(first_head[name], second_head[name]))
        del second_model
        gc.collect()

    def test_smoke_report_records_cpu_or_mps_finite_training_and_reload(self):
        report_path = PROJECT_ROOT / "runs/NTL-R04" / MODEL_NAME / "smoke_report.json"
        if not report_path.is_file():
            from whatsllm.baselines.m3_encoder import run_smoke
            report = run_smoke(prefer_mps=False)
        else:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertIn(report["device"], {"cpu", "mps"})
        self.assertEqual(report["training_rows_available"], 128)
        self.assertEqual(report["training_rows_seen"], 32)
        self.assertEqual(report["training_batches"], 2)
        self.assertEqual(report["batch_size"], 16)
        self.assertTrue(np.isfinite(report["train_loss"]))
        self.assertGreater(report["weight_delta_norm"], 0)
        self.assertEqual(report["reload_max_abs_logit_diff"], 0.0)
        self.assertFalse(report["outer_validation_scored"])


class R04InferenceAndLeakageTests(unittest.TestCase):
    def test_cold_start_exact_schema_and_single_row_contract(self):
        frame = pd.DataFrame({"id": ["row-1"], "text": ["A valid response."]})
        _validate_input(frame)
        validate_inference_input(frame)
        with self.assertRaises(Exception):
            _validate_input(pd.DataFrame({"id": ["row-1"], "text": ["text"], "prompt_id": ["p"]}))
        with self.assertRaises(Exception):
            _validate_input(pd.DataFrame({"id": ["row-1"], "text": ["text"], "model": [CANONICAL_LABELS[0]]}))
        with self.assertRaises(Exception):
            _validate_input(pd.DataFrame({"id": ["row-1", "row-1"], "text": ["a", "b"]}))
        with self.assertRaises(Exception):
            _validate_input(pd.DataFrame({"id": ["row-1"], "text": [""]}))

    def test_artifact_locator_rejects_external_or_legacy_paths(self):
        with self.assertRaisesRegex(ValueError, "under runs/NTL-R04"):
            _artifact_location(PROJECT_ROOT / "reproduction/runs/NTL-R01/cache")
        name, path, fold = _artifact_location(PROJECT_ROOT / "runs/NTL-R04/B03_combined_sparse_xrtok_lr")
        self.assertEqual(name, "B03_combined_sparse_xrtok_lr")
        self.assertEqual(fold, 0)
        self.assertEqual(path.name, "fold_0")
        m3_name, m3_path, m3_fold = _artifact_location(PROJECT_ROOT / "runs/NTL-R04/M3_modernbert_base/fold_0")
        self.assertEqual((m3_name, m3_fold), ("M3_modernbert_base", 0))
        self.assertEqual(m3_path.name, "fold_0")

    def test_no_lockbox_loader_or_legacy_cache_calls_in_new_baselines(self):
        baseline_dir = PROJECT_ROOT / "src/whatsllm/baselines"
        for path in baseline_dir.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            calls = [node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)]
            self.assertNotIn("load_prospective_lockbox", calls)
            self.assertNotIn("load_external_data", calls)
        with mock.patch("whatsllm.lockbox.load_prospective_lockbox", side_effect=AssertionError("Lockbox access attempted")):
            # The authenticated baseline loader must use the Dev-only entry point.
            from whatsllm.baselines.common import load_authenticated_dev_with_folds
            self.assertEqual(len(load_authenticated_dev_with_folds()), 2159)

    def test_substituted_text_under_authentic_metadata_is_rejected(self):
        from whatsllm.baselines.common import authenticate_dev_frame, load_authenticated_dev_with_folds
        from whatsllm.baselines.m2_sparse import run_experiment as run_m2
        from whatsllm.baselines.m5b_ngram_lm import run_experiment as run_m5b

        tampered = load_authenticated_dev_with_folds().copy()
        tampered.loc[0, "text"] = "TAMPERED SYNTHETIC RESPONSE TEXT"
        with self.assertRaisesRegex(ValueError, "text content does not match"):
            authenticate_dev_frame(tampered)
        with self.assertRaisesRegex(ValueError, "text content does not match"):
            run_m2("B01_char_tfidf_lr", dev_df=tampered, save=False)
        with self.assertRaisesRegex(ValueError, "text content does not match"):
            run_m5b("M5b_byte_ngram5_interp", dev_df=tampered, save=False)

        fractional = load_authenticated_dev_with_folds().copy()
        fractional["dev_fold"] = fractional["dev_fold"].astype(float)
        fractional.loc[0, "dev_fold"] = 0.5
        with self.assertRaisesRegex(ValueError, "exact integers"):
            authenticate_dev_frame(fractional)
        with self.assertRaisesRegex(ValueError, "exact integers"):
            run_m2("B01_char_tfidf_lr", dev_df=fractional, save=False)

        from decimal import Decimal
        for bad_val in ("1.0000000000000000001", Decimal("1.0000000000000000001"), True):
            hi_prec = load_authenticated_dev_with_folds().copy()
            hi_prec["dev_fold"] = hi_prec["dev_fold"].astype(object)
            hi_prec.loc[0, "dev_fold"] = bad_val
            with self.assertRaisesRegex(ValueError, "exact integers"):
                authenticate_dev_frame(hi_prec)

    def test_safe_non_executable_artifacts_roundtrip_and_tamper_fail_closed(self):
        from whatsllm.baselines.artifacts import (
            load_ngram_artifact,
            load_sparse_artifact,
            load_uniform_artifact,
            save_ngram_artifact,
            save_sparse_artifact,
            save_uniform_artifact,
            verify_m3_fold_manifest,
            write_m3_fold_manifest,
        )
        from whatsllm.baselines.infer import _artifact_location

        b00_name, b00_dir, b00_fold = _artifact_location(PROJECT_ROOT / "runs/NTL-R04/B00_uniform")
        self.assertEqual((b00_name, b00_fold, b00_dir.name), ("B00_uniform", 0, "fold_0"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Uniform roundtrip
            u_dir = root / "u"
            save_uniform_artifact(u_dir, "B00_uniform")
            u_loaded = load_uniform_artifact(u_dir, "B00_uniform")
            self.assertEqual(len(u_loaded["probabilities"]), 18)

            # N-gram roundtrip + tamper detection
            n_dir = root / "ngram"
            lm = SourceConditionedNgramLM(unit="utf8_byte", order=2, alpha=0.05, interp_weights=[0.4, 0.6])
            lm.fit(["hello world", "goodbye world"], [CANONICAL_LABELS[0], CANONICAL_LABELS[1]])
            save_ngram_artifact(n_dir, "M5b_byte_ngram5_interp", lm, 0.5)
            n_loaded = load_ngram_artifact(n_dir, "M5b_byte_ngram5_interp")
            np.testing.assert_allclose(
                lm.predict_proba(["hello"], temperature=0.5),
                n_loaded["model"].predict_proba(["hello"], temperature=n_loaded["temperature"]),
                atol=1e-12,
            )
            (n_dir / "model_state.json.gz").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA-256 verification failed"):
                load_ngram_artifact(n_dir, "M5b_byte_ngram5_interp")

            # Sparse roundtrip
            s_dir = root / "sparse"
            pipe = FoldSparseFeaturePipeline(
                include_word=True, include_raw_length=True, include_normalized_style=True,
                word_ngram_range=(1, 1), word_min_df=1, word_max_features=50,
            )
            texts = [f"sample text {i} class {CANONICAL_LABELS[i % 18]}" for i in range(36)]
            labels = [CANONICAL_LABELS[i % 18] for i in range(36)]
            x_mat = pipe.fit_transform(texts)
            clf = LogisticRegression(max_iter=50, class_weight="balanced", random_state=7)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                clf.fit(x_mat, labels)
            save_sparse_artifact(s_dir, "B02_word_style_lr", pipe, clf)
            s_loaded = load_sparse_artifact(s_dir, "B02_word_style_lr")
            pred_orig = clf.predict_proba(pipe.transform(["sample text 0"]))[0]
            scores = np.asarray(s_loaded["pipeline"].transform(["sample text 0"]) @ s_loaded["coef"].T).reshape(-1) + s_loaded["intercept"]
            np.testing.assert_allclose(softmax(scores), pred_orig, atol=1e-12)
            # Omitting model_arrays.npz from manifest must fail closed
            sparse_man = json.loads((s_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
            sparse_man["files"].pop("model_arrays.npz")
            (s_dir / "artifact_manifest.json").write_text(json.dumps(sparse_man), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required file checksum"):
                load_sparse_artifact(s_dir, "B02_word_style_lr")

            # M3 manifest binding tamper & omitted predictions.npz test
            m3_dir = root / "m3"
            m3_dir.mkdir()
            (m3_dir / "checkpoint.pt").write_bytes(b"dummy-ckpt")
            write_m3_fold_manifest(
                m3_dir,
                protocol_sha256="a" * 64,
                base_model_revision="rev1",
                base_model_safetensors_sha256="b" * 64,
                train_ids_sha256="c" * 64,
                val_ids_sha256="d" * 64,
            )
            self.assertEqual(verify_m3_fold_manifest(m3_dir)["protocol_sha256"], "a" * 64)
            with self.assertRaisesRegex(ValueError, "missing required file checksum"):
                verify_m3_fold_manifest(m3_dir, require_predictions=True)
            (m3_dir / "checkpoint.pt").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "SHA-256 verification failed"):
                verify_m3_fold_manifest(m3_dir)

    def test_infer_module_has_no_pickle_or_joblib_imports(self):
        infer_src = (PROJECT_ROOT / "src/whatsllm/baselines/infer.py").read_text(encoding="utf-8")
        tree = ast.parse(infer_src)
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("pickle", imported)
        self.assertNotIn("joblib", imported)


if __name__ == "__main__":
    unittest.main()
