"""Deterministic tests for Track A1 curation and A3 admission/training gates."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import log_loss

from whatsllm.experiments.r05b_data01 import track_a_curate as curate
from whatsllm.experiments.r05b_data01 import track_a_train as train
from whatsllm.schema import CANONICAL_LABELS


def _source_rows(group_count: int = 1) -> pd.DataFrame:
    aliases = {label: next(key for key, value in curate.MODEL_ID_TO_CANONICAL.items() if value == label) for label in CANONICAL_LABELS}
    rows = []
    for group_index in range(group_count):
        for label_index, label in enumerate(CANONICAL_LABELS):
            model_id = aliases[label]
            rows.append(
                {
                    "id": f"synthetic-{group_index}-{label_index}",
                    "prompt_id": f"prompt-{group_index}",
                    "split": "new",
                    "model": label,
                    "text": f"synthetic response for class {label} prompt {group_index}",
                    "requested_model_id": model_id,
                    "served_model_id": model_id,
                    "provider_route": "openai",
                    "finish_reason": "stop",
                    "max_shared_8grams_comp": 0,
                    "prompt_sent": f"synthetic prompt text {group_index}",
                    "is_refusal": False,
                    "is_truncated": False,
                    "is_empty": False,
                    "has_markdown": False,
                    "in_word_range": True,
                    "passes_funnel": True,
                    "passes_funnel_regen": True,
                    "input_tokens": 20,
                    "output_tokens": 30,
                    "reasoning_tokens": 0,
                    "cost_usd": 0.001,
                    "word_min": 1,
                    "word_max": 200,
                    "target_words": 30,
                    "n_words": 8,
                    "dataset_version_added": "synthetic-v1",
                    "attempt": 1,
                    "source_prompt_id": f"prompt-{group_index}",
                    "_csv_row_index": group_index * len(CANONICAL_LABELS) + label_index,
                }
            )
    return pd.DataFrame(rows)


def _synthetic_dev() -> pd.DataFrame:
    rows = []
    for fold in range(5):
        for label_index, label in enumerate(CANONICAL_LABELS):
            rows.append(
                {
                    "id": f"dev-{fold}-{label_index}",
                    "prompt_id": f"official-prompt-{fold}",
                    "dev_fold": fold,
                    "text": f"official training example fold {fold} class {label} token {label_index}",
                    "model": label,
                }
            )
    return pd.DataFrame(rows)


def _synthetic_candidate() -> pd.DataFrame:
    rows = []
    for prompt_index in range(2):
        for label_index, label in enumerate(CANONICAL_LABELS):
            rows.append(
                {
                    "id": f"external-{prompt_index}-{label_index}",
                    "original_row_id": f"external-row-{prompt_index}-{label_index}",
                    "prompt_group": f"public-prompt-{prompt_index}",
                    "model": label,
                    "text": f"external admitted example group {prompt_index} class {label} token {label_index}",
                    "provider_route": "openai",
                    "rejection_reason": "NONE",
                }
            )
    return pd.DataFrame(rows)


def _fully_approved_manifest(candidate_sha256: str) -> dict[str, object]:
    return {
        "admission_status": "ADMITTED",
        "no_training_authorized": False,
        "candidate_sha256": candidate_sha256,
        "admission_gate_checklist": {
            "controller_admission_approval": "GRANTED",
            "competition_rules_clearance": "VERIFIED",
            "upstream_provider_terms_clearance": "VERIFIED",
            "license_and_dataset_card_metadata": "VERIFIED",
            "row_level_generation_provenance": "VERIFIED",
            "unverified": {},
        },
    }


class _TrackingPipeline:
    """Small fold-local vectorizer used to keep the fixture independent of assets."""

    instances: list["_TrackingPipeline"] = []

    def __init__(self) -> None:
        self.fit_texts: list[str] = []
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=1)
        self.instances.append(self)

    def fit_transform(self, texts: list[str]):
        self.fit_texts = list(texts)
        return self.vectorizer.fit_transform(texts)

    def transform(self, texts: list[str]):
        return self.vectorizer.transform(texts)


class TrackACurationTests(unittest.TestCase):
    def test_real_source_conservation_and_bitwise_repeatability(self) -> None:
        first = curate.build_artifacts()
        second = curate.build_artifacts()
        self.assertEqual(set(first), set(second))
        for filename in first:
            self.assertEqual(hashlib.sha256(first[filename]).hexdigest(), hashlib.sha256(second[filename]).hexdigest())

        frames = [
            pd.read_parquet(io.BytesIO(first[curate.OUTPUT_FILES[key]]), engine="pyarrow")
            for key in ("candidate", "incomplete_pool", "quarantine")
        ]
        summary = json.loads(first[curate.OUTPUT_FILES["rejection_summary"]].decode("utf-8"))
        manifest = json.loads(first[curate.OUTPUT_FILES["admission_manifest"]].decode("utf-8"))
        prompt_stats = json.loads(first[curate.OUTPUT_FILES["prompt_group_stats"]].decode("utf-8"))
        self.assertEqual(sum(map(len, frames)), 4158)
        required_columns = {
            "source_id", "source_version", "original_row_id", "prompt_group", "requested_model_id",
            "served_model_id", "provider_route", "served_provider", "generated_at_utc", "reasoning_setting",
            "finish_reason", "finish_reason_norm", "input_tokens", "output_tokens", "reasoning_tokens", "cost_usd",
            "call_id", "response_id", "domain", "task_type", "topic", "style", "opening_phrase", "word_min",
            "word_max", "target_words", "n_words", "is_refusal", "is_truncated", "is_empty", "has_markdown",
            "in_word_range", "passes_funnel", "passes_funnel_regen", "funnel_fail_step", "max_shared_8grams_comp",
            "dataset_version_added", "attempt", "source_prompt_id", "rejection_reason", "text",
        }
        for frame in frames:
            self.assertTrue(required_columns.issubset(frame.columns))
        ids = [set(frame["original_row_id"]) for frame in frames]
        self.assertEqual(len(ids[0] & ids[1]), 0)
        self.assertEqual(len(ids[0] & ids[2]), 0)
        self.assertEqual(len(ids[1] & ids[2]), 0)
        self.assertTrue(summary["mutual_exclusion_proof"]["row_count_conserved"])
        self.assertEqual(summary["original_prompt_group_count"], 231)
        self.assertEqual(manifest["admission_status"], "ADMISSION_PENDING")
        self.assertTrue(manifest["no_training_authorized"])
        self.assertTrue(summary["determinism_check"]["all_final_output_bytes_equal"])
        reconstructed = next(
            item
            for item in prompt_stats["cross_source_normalized_hash_overlap"]["prompt_sources"]
            if item["source_name"] == "reconstructed_train_prompts"
        )
        self.assertEqual(reconstructed["path"], curate.RECONSTRUCTED_PROMPTS_PATH.relative_to(curate.PROJECT_ROOT).as_posix())
        self.assertEqual(reconstructed["status"], "PRESENT")
        self.assertEqual(reconstructed["row_count"], 150)
        self.assertEqual(reconstructed["shared_unique_normalized_prompt_hashes"], 0)
        reconstructed_checks = prompt_stats["cross_source_normalized_hash_overlap"]["reconstructed_train_prompt_checks"]
        self.assertEqual(reconstructed_checks["target_prompt_hash_overlap"], 0)
        self.assertEqual(reconstructed_checks["prompt_sent_rows_with_normalized_hash_overlap"], 0)
        self.assertEqual(reconstructed_checks["response_rows_with_normalized_hash_overlap"], 0)

    def test_independent_intersection_counts_kaggle_proxy_and_r03(self) -> None:
        source = _source_rows()
        source.loc[0, "provider_route"] = "kaggle_proxy"
        quarantine_id = curate._r03_identity_hash(source.loc[0, "id"], 0)
        result = curate.curate_frame(source, quarantined_hashes={quarantine_id})
        summary = result["summary"]
        self.assertEqual(summary["per_rule_independent_row_counts"][curate.RULE_CODES[1]], 1)
        self.assertEqual(summary["per_rule_independent_row_counts"][curate.RULE_CODES[2]], 1)
        self.assertEqual(summary["required_r2_kaggle_proxy_intersection"]["R2_route_rule_intersects_R3_rule_rows"], 1)
        self.assertEqual(summary["required_r2_kaggle_proxy_intersection"]["kaggle_proxy_route_intersects_R3_rule_rows"], 1)
        self.assertEqual(len(result["quarantine"]), 18)
        self.assertEqual(len(result["candidate"]), 0)
        self.assertEqual(len(result["incomplete_pool"]), 0)

    def test_non_r3_failure_moves_clean_rows_to_incomplete_without_padding(self) -> None:
        source = _source_rows()
        source.loc[0, "provider_route"] = "kaggle_proxy"
        result = curate.curate_frame(source)
        self.assertEqual(len(result["candidate"]), 0)
        self.assertEqual(len(result["incomplete_pool"]), 17)
        self.assertEqual(len(result["quarantine"]), 1)
        self.assertEqual(len(set(result["incomplete_pool"]["original_row_id"])), 17)
        self.assertEqual(len(set(result["quarantine"]["original_row_id"])), 1)
        self.assertTrue(result["incomplete_pool"]["rejection_reason"].str.contains("R5_INCOMPLETE_PROMPT_GROUP").all())
        self.assertEqual(len(result["incomplete_pool"]) + len(result["quarantine"]), 18)

    def test_one_r03_hit_quarantines_entire_prompt_group(self) -> None:
        source = _source_rows()
        quarantine_id = curate._r03_identity_hash(source.loc[4, "id"], 4)
        result = curate.curate_frame(source, quarantined_hashes={quarantine_id})
        self.assertEqual(len(result["quarantine"]), 18)
        self.assertEqual(len(result["candidate"]), 0)
        self.assertEqual(len(result["incomplete_pool"]), 0)
        self.assertTrue(result["quarantine"]["rejection_reason"].str.contains("R5_GROUP_TAINTED_BY_R3").all())

    def test_label_id_mismatch_and_kaggle_proxy_are_independently_rejected(self) -> None:
        source = _source_rows()
        other_model = next(label for label in CANONICAL_LABELS if label != source.loc[0, "model"])
        mismatched_id = next(key for key, label in curate.MODEL_ID_TO_CANONICAL.items() if label == other_model)
        source.loc[0, "served_model_id"] = mismatched_id
        source.loc[0, "provider_route"] = "kaggle_proxy"
        result = curate.curate_frame(source)
        self.assertTrue(result["rule_masks"][curate.RULE_CODES[0]][0])
        self.assertTrue(result["rule_masks"][curate.RULE_CODES[1]][0])
        self.assertEqual(len(result["quarantine"]), 1)
        codes = result["quarantine"].iloc[0]["rejection_reason"].split("|")
        self.assertIn(curate.RULE_CODES[0], codes)
        self.assertIn(curate.RULE_CODES[1], codes)
        self.assertEqual(len(result["incomplete_pool"]), 17)


class TrackATrainingTests(unittest.TestCase):
    def test_pending_manifest_refuses_before_opening_candidate_or_fitting(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "admission_manifest.json"
            missing_candidate = root / "candidate-does-not-exist.parquet"
            manifest.write_text(json.dumps({"admission_status": "ADMISSION_PENDING"}), encoding="utf-8")
            with self.assertRaises(PermissionError):
                train.require_admitted_candidate(manifest, missing_candidate)
            with self.assertRaises(PermissionError):
                train.run_d0_d1(manifest, missing_candidate, dev_df=_synthetic_dev())
            status = train.main(["--manifest", str(manifest), "--candidate", str(missing_candidate), "--check-only"])
            self.assertEqual(status, 0)

    def test_admitted_manifest_candidate_hash_tampering_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate = root / "candidate.parquet"
            candidate.write_bytes(b"tampered bytes")
            manifest = root / "admission_manifest.json"
            manifest.write_text(
                json.dumps(_fully_approved_manifest("0" * 64)),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                train.require_admitted_candidate(manifest, candidate)
            with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                train.run_d0_d1(manifest, candidate, dev_df=_synthetic_dev())

    def test_admitted_but_no_training_authorized_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "admission_manifest.json"
            candidate = root / "candidate-does-not-exist.parquet"
            payload = _fully_approved_manifest("0" * 64)
            payload["no_training_authorized"] = True
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "no_training_authorized"):
                train.require_admitted_candidate(manifest, candidate)

    def test_admitted_but_unapproved_or_unverified_checklist_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "admission_manifest.json"
            candidate = root / "candidate-does-not-exist.parquet"
            payload = _fully_approved_manifest("0" * 64)
            payload["admission_gate_checklist"]["controller_admission_approval"] = "NOT_GRANTED"
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(PermissionError):
                train.require_admitted_candidate(manifest, candidate)

            payload = _fully_approved_manifest("0" * 64)
            payload["admission_gate_checklist"]["unverified"] = {"provider_terms": "UNKNOWN"}
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "unverified"):
                train.require_admitted_candidate(manifest, candidate)

    def test_false_verified_checklist_entry_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "admission_manifest.json"
            candidate = root / "candidate-does-not-exist.parquet"
            payload = _fully_approved_manifest("0" * 64)
            payload["admission_gate_checklist"]["verified"] = {
                "exact_source_file_sha256": False,
            }
            manifest.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(PermissionError, "strictly true"):
                train.require_admitted_candidate(manifest, candidate)

    def test_all_required_approval_occurrences_reject_contradictions(self) -> None:
        contradictions = (
            ("GRANTED", "DENIED"),
            ("DENIED", "GRANTED"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "admission_manifest.json"
            candidate = root / "candidate-does-not-exist.parquet"
            for top_level, nested in contradictions:
                with self.subTest(top_level=top_level, nested=nested):
                    payload = _fully_approved_manifest("0" * 64)
                    payload["controller_admission_approval"] = top_level
                    payload["admission_gate_checklist"]["nested_review"] = {
                        "controller_admission_approval": nested,
                    }
                    manifest.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(PermissionError):
                        train.require_admitted_candidate(manifest, candidate)

    def test_unverified_key_case_and_whitespace_variants_are_rejected(self) -> None:
        variants = (
            ("top-level case variant", {"Unverified": {"x": False}}),
            ("nested whitespace variant", {"nested": {" unverified ": False}}),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "admission_manifest.json"
            candidate = root / "candidate-does-not-exist.parquet"
            for name, variant in variants:
                with self.subTest(name=name):
                    payload = _fully_approved_manifest("0" * 64)
                    checklist = payload["admission_gate_checklist"]
                    checklist.pop("unverified")
                    checklist.update(variant)
                    manifest.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(PermissionError):
                        train.require_admitted_candidate(manifest, candidate)

    def test_manifest_json_rejects_exact_and_normalized_duplicate_keys(self) -> None:
        required_checklist = (
            '"admission_gate_checklist":{'
            '"controller_admission_approval":"GRANTED",'
            '"competition_rules_clearance":"VERIFIED",'
            '"upstream_provider_terms_clearance":"VERIFIED",'
            '"license_and_dataset_card_metadata":"VERIFIED",'
            '"row_level_generation_provenance":"VERIFIED",'
            '"unverified":{}}'
        )
        shared_prefix = (
            '{"admission_status":"ADMITTED",'
            '"no_training_authorized":false,'
            f'"candidate_sha256":"{"0" * 64}",'
        )
        duplicate_pairs = (
            (
                "exact duplicate",
                '"controller_admission_approval":"DENIED",'
                '"controller_admission_approval":"GRANTED"',
            ),
            (
                "normalized collision",
                '"controller_admission_approval":"DENIED",'
                '" Controller_Admission_Approval ":"GRANTED"',
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "admission_manifest.json"
            candidate = root / "candidate-does-not-exist.parquet"
            for name, approval_pair in duplicate_pairs:
                with self.subTest(name=name):
                    raw_manifest = f"{shared_prefix}{approval_pair},{required_checklist}}}"
                    manifest.write_text(raw_manifest, encoding="utf-8")
                    with self.assertRaises(PermissionError):
                        train.require_admitted_candidate(manifest, candidate)

    def test_candidate_parquet_is_decoded_from_the_single_hashed_byte_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_path = root / "candidate.parquet"
            manifest_path = root / "admission_manifest.json"
            original_frame = _synthetic_candidate()
            original_frame.to_parquet(candidate_path, engine="pyarrow", index=False)
            original_bytes = candidate_path.read_bytes()

            swapped_frame = original_frame.copy(deep=True)
            swapped_frame.loc[0, "text"] = "replacement injected after byte snapshot"
            swapped_buffer = io.BytesIO()
            swapped_frame.to_parquet(swapped_buffer, engine="pyarrow", index=False)
            swapped_bytes = swapped_buffer.getvalue()
            manifest_path.write_text(
                json.dumps(_fully_approved_manifest(hashlib.sha256(original_bytes).hexdigest())),
                encoding="utf-8",
            )

            real_read_bytes = Path.read_bytes
            real_read_parquet = pd.read_parquet
            candidate_reads: list[Path] = []
            decoded_snapshots: list[bytes] = []

            def read_bytes_spy(path: Path) -> bytes:
                if path == candidate_path:
                    candidate_reads.append(path)
                    snapshot = real_read_bytes(path)
                    candidate_path.write_bytes(swapped_bytes)
                    return snapshot
                return real_read_bytes(path)

            def read_parquet_spy(source, *args, **kwargs):
                if isinstance(source, io.BytesIO):
                    decoded_snapshots.append(source.getvalue())
                else:
                    self.fail("candidate parquet must be decoded from the hashed in-memory byte snapshot")
                return real_read_parquet(source, *args, **kwargs)

            with patch.object(Path, "read_bytes", new=read_bytes_spy), patch.object(
                train.pd, "read_parquet", new=read_parquet_spy
            ):
                bundle = train.require_admitted_candidate(manifest_path, candidate_path)

            self.assertEqual(candidate_reads, [candidate_path])
            self.assertEqual(decoded_snapshots, [original_bytes])
            self.assertEqual(bundle.candidate.loc[0, "text"], original_frame.loc[0, "text"])
            self.assertNotEqual(bundle.candidate.loc[0, "text"], swapped_frame.loc[0, "text"])

    def test_fit_paired_cv_rejects_raw_dataframe_before_estimator_fit(self) -> None:
        _TrackingPipeline.instances.clear()
        with patch.object(train.LogisticRegression, "fit", autospec=True) as estimator_fit:
            with self.assertRaises(PermissionError):
                train.fit_paired_cv(
                    _synthetic_dev(),
                    _synthetic_candidate(),
                    pipeline_factory=_TrackingPipeline,
                )
            estimator_fit.assert_not_called()
        self.assertEqual(_TrackingPipeline.instances, [])

    def test_modified_verified_bundle_is_rejected_before_estimator_fit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_path = root / "candidate.parquet"
            manifest_path = root / "admission_manifest.json"
            _synthetic_candidate().to_parquet(candidate_path, engine="pyarrow", index=False)
            manifest_path.write_text(
                json.dumps(_fully_approved_manifest(train.sha256_file(candidate_path))),
                encoding="utf-8",
            )
            bundle = train.require_admitted_candidate(manifest_path, candidate_path)
            bundle.candidate.loc[0, "text"] = "modified after admission"
            with patch.object(train.LogisticRegression, "fit", autospec=True) as estimator_fit:
                with self.assertRaisesRegex(PermissionError, "modified"):
                    train.fit_paired_cv(_synthetic_dev(), bundle, pipeline_factory=_TrackingPipeline)
                estimator_fit.assert_not_called()

    def test_float64_log_loss_clipping_matches_metrics_sklearn_rule(self) -> None:
        labels = list(CANONICAL_LABELS)
        probabilities = np.zeros((len(labels), len(CANONICAL_LABELS)), dtype=np.float64)
        for row in range(len(labels)):
            probabilities[row, (row + 1) % len(CANONICAL_LABELS)] = 1.0
        actual = train._float64_log_loss(labels, probabilities)
        expected = log_loss(labels, probabilities, labels=list(CANONICAL_LABELS))
        self.assertAlmostEqual(actual, expected, places=12)

    def test_synthetic_admitted_d0_d1_fold_local_weighting_and_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_path = root / "candidate.parquet"
            manifest_path = root / "admission_manifest.json"
            candidate = _synthetic_candidate()
            candidate.to_parquet(candidate_path, engine="pyarrow", index=False)
            manifest_path.write_text(
                json.dumps(_fully_approved_manifest(train.sha256_file(candidate_path))),
                encoding="utf-8",
            )

            _TrackingPipeline.instances.clear()
            verified_bundle = train.require_admitted_candidate(manifest_path, candidate_path)
            self.assertTrue(verified_bundle.verified)
            self.assertIsInstance(verified_bundle, train._VerifiedCandidateBundle)
            result = train.fit_paired_cv(
                _synthetic_dev(),
                verified_bundle,
                pipeline_factory=_TrackingPipeline,
                bootstrap_resamples=2000,
                seed=12345,
                enforce_r04_contract=False,
            )

        self.assertEqual(len(result["d0"]["folds"]), 5)
        self.assertEqual(len(result["d1"]["folds"]), 5)
        self.assertEqual(result["bootstrap"]["n_resamples"], 2000)
        self.assertGreater(result["bootstrap"]["n_scoreable_draws"], 0)
        self.assertEqual(result["bootstrap"]["log_loss_clip_epsilon"], np.finfo(np.float64).eps)
        self.assertEqual(
            result["bootstrap"]["balanced_accuracy"]["D1_minus_D0"],
            result["paired_balanced_accuracy_crosscheck_metrics_py"]["delta_b_minus_a"],
        )
        self.assertEqual(len(_TrackingPipeline.instances), 10)
        for fold in range(5):
            d0_fit = _TrackingPipeline.instances[2 * fold].fit_texts
            d1_fit = _TrackingPipeline.instances[2 * fold + 1].fit_texts
            val_texts = [
                f"official training example fold {fold} class {label} token {index}"
                for index, label in enumerate(CANONICAL_LABELS)
            ]
            self.assertFalse(set(val_texts).intersection(d0_fit))
            self.assertFalse(set(val_texts).intersection(d1_fit))
            self.assertTrue(any(value.startswith("external admitted example") for value in d1_fit))
            self.assertFalse(any(value.startswith("external admitted example") for value in d0_fit))
            self.assertEqual(result["d0"]["folds"][str(fold)]["external_train_rows"], 0)
            self.assertEqual(result["d1"]["folds"][str(fold)]["external_train_rows"], 36)
            contract = result["d1"]["folds"][str(fold)]["sample_weight_contract"]
            self.assertEqual(contract["official_external_base_ratio"], "1.0:0.5")
            self.assertTrue(contract["effective_weight_total_equal_for_all_classes"])
            class_totals = list(contract["effective_weight_summary"]["effective_total_weight_by_class"].values())
            self.assertTrue(np.allclose(class_totals, class_totals[0], rtol=0.0, atol=1e-12))
            for values in contract["per_class_domain_weight_totals"].values():
                self.assertEqual(values["official_domain_weight_per_row"], 1.0)
                self.assertEqual(values["external_domain_weight_per_row"], 0.5)
                self.assertAlmostEqual(values["official_to_external_effective_row_weight_ratio"], 2.0)


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
