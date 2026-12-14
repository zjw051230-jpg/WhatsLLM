from __future__ import annotations

import hashlib
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow.parquet as pq

from whatsllm import csv_utils, lockbox
from whatsllm.experiments.r05b_data01 import track_a_train
from whatsllm.experiments.r05b_data02 import run_b03_data02 as data02
from whatsllm.schema import CANONICAL_LABELS


class ScopedAdmissionTests(unittest.TestCase):
    def _research_manifest(self) -> dict:
        return json.loads(data02.DATA02_MANIFEST_PATH.read_text(encoding="utf-8"))

    def _write_manifest(self, directory: str, payload: dict) -> Path:
        path = Path(directory) / "manifest.json"
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return path

    def test_submission_scope_rejects_local_only_manifest_before_candidate_open(self) -> None:
        with self.assertRaises(PermissionError):
            track_a_train.require_admitted_candidate(
                data02.DATA02_MANIFEST_PATH,
                data02.CANDIDATE_PATH,
            )

    def test_local_scope_rejects_data01_pending_manifest(self) -> None:
        with self.assertRaises(PermissionError):
            track_a_train.require_admitted_candidate(
                data02.DATA01_MANIFEST_PATH,
                data02.CANDIDATE_PATH,
                allowed_scope="LOCAL_RESEARCH_ONLY",
            )

    def test_local_scope_requires_no_submission_authorization(self) -> None:
        payload = self._research_manifest()
        payload["no_submission_authorized"] = False
        with tempfile.TemporaryDirectory() as directory:
            manifest = self._write_manifest(directory, payload)
            with self.assertRaisesRegex(PermissionError, "no_submission_authorized"):
                track_a_train.require_admitted_candidate(
                    manifest,
                    data02.CANDIDATE_PATH,
                    allowed_scope="LOCAL_RESEARCH_ONLY",
                )

    def test_local_scope_rejects_false_contradictory_and_unverified_checklists(self) -> None:
        variants = []
        false_value = self._research_manifest()
        false_value["admission_gate_checklist"]["local_research_checklist"][
            "r03_quarantine_and_zero_official_overlap_verified"
        ] = False
        variants.append(("false", false_value))
        contradictory = self._research_manifest()
        contradictory["admission_gate_checklist"]["local_research_checklist"][
            "controller_conditional_research_approval"
        ] = "DENIED"
        variants.append(("contradictory", contradictory))
        unverified = self._research_manifest()
        unverified["admission_gate_checklist"]["local_research_checklist"]["unverified"] = {
            "data_source": "PENDING"
        }
        variants.append(("unverified", unverified))
        for name, payload in variants:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                manifest = self._write_manifest(directory, payload)
                with self.assertRaises(PermissionError):
                    track_a_train.require_admitted_candidate(
                        manifest,
                        data02.CANDIDATE_PATH,
                        allowed_scope="LOCAL_RESEARCH_ONLY",
                    )

    def test_local_scope_requires_exact_nine_key_checklist(self) -> None:
        expected = {
            "candidate_sha256_matches_data01_curated_asset": True,
            "controller_conditional_research_approval": "GRANTED",
            "kaggle_overview_and_rules_2_6_a_public_external_data_verified": "VERIFIED",
            "kaggle_staff_discussion_752084_community_datasets_and_gemini37_verified": "VERIFIED",
            "model_identity_vertex_gemini37_and_dated_gpt55_zero_kaggle_proxy": "VERIFIED",
            "non_generative_local_classifier_research_scope_only": True,
            "original_publisher_cc_by_4_0_split_new_verified": "VERIFIED",
            "r03_quarantine_and_zero_official_overlap_verified": True,
            "user_local_research_training_authorization": "GRANTED",
        }
        for missing_key in expected:
            payload = self._research_manifest()
            del payload["admission_gate_checklist"]["local_research_checklist"][missing_key]
            with self.subTest(missing=missing_key), tempfile.TemporaryDirectory() as directory:
                manifest = self._write_manifest(directory, payload)
                with self.assertRaises(PermissionError):
                    track_a_train.require_admitted_candidate(
                        manifest,
                        data02.CANDIDATE_PATH,
                        allowed_scope="LOCAL_RESEARCH_ONLY",
                    )

        payload = self._research_manifest()
        payload["admission_gate_checklist"]["local_research_checklist"]["arbitrary_extra"] = True
        with tempfile.TemporaryDirectory() as directory:
            manifest = self._write_manifest(directory, payload)
            with self.assertRaisesRegex(PermissionError, "exact allowlist"):
                track_a_train.require_admitted_candidate(
                    manifest,
                    data02.CANDIDATE_PATH,
                    allowed_scope="LOCAL_RESEARCH_ONLY",
                )

        payload = self._research_manifest()
        payload["admission_gate_checklist"]["local_research_checklist"][
            "candidate_sha256_matches_data01_curated_asset"
        ] = 1
        with tempfile.TemporaryDirectory() as directory:
            manifest = self._write_manifest(directory, payload)
            with self.assertRaises(PermissionError):
                track_a_train.require_admitted_candidate(
                    manifest,
                    data02.CANDIDATE_PATH,
                    allowed_scope="LOCAL_RESEARCH_ONLY",
                )

    def test_local_scope_rejects_fake_submission_verification(self) -> None:
        payload = self._research_manifest()
        payload["admission_gate_checklist"]["competition_submission_checklist"][
            "mirror_v13_csv_byte_identity_and_provenance_jsonl_local_verification"
        ] = "VERIFIED"
        with tempfile.TemporaryDirectory() as directory:
            manifest = self._write_manifest(directory, payload)
            with self.assertRaisesRegex(PermissionError, "competition_submission_checklist"):
                track_a_train.require_admitted_candidate(
                    manifest,
                    data02.CANDIDATE_PATH,
                    allowed_scope="LOCAL_RESEARCH_ONLY",
                )

    def test_local_scope_rejects_duplicate_and_normalized_json_keys(self) -> None:
        raw = data02.DATA02_MANIFEST_PATH.read_text(encoding="utf-8")
        duplicate = raw.replace(
            '"no_submission_authorized": true,',
            '"no_submission_authorized": true, "no_submission_authorized": true,',
            1,
        )
        colliding = raw.replace(
            '"no_submission_authorized": true,',
            '"no_submission_authorized": true, " No_Submission_Authorized ": true,',
            1,
        )
        for name, text in (("duplicate", duplicate), ("normalized_collision", colliding)):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                manifest = Path(directory) / "manifest.json"
                manifest.write_text(text, encoding="utf-8")
                with self.assertRaises(PermissionError):
                    track_a_train.require_admitted_candidate(
                        manifest,
                        data02.CANDIDATE_PATH,
                        allowed_scope="LOCAL_RESEARCH_ONLY",
                    )

    def test_local_scope_accepts_candidate_and_tags_research_only_bundle(self) -> None:
        bundle = track_a_train.require_admitted_candidate(
            data02.DATA02_MANIFEST_PATH,
            data02.CANDIDATE_PATH,
            allowed_scope="LOCAL_RESEARCH_ONLY",
        )
        self.assertEqual(len(bundle.candidate), 2466)
        self.assertEqual(bundle.candidate["prompt_group"].nunique(), 137)
        self.assertEqual(bundle.candidate_sha256, "e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b")
        self.assertEqual(bundle.training_scope, "LOCAL_RESEARCH_ONLY")
        self.assertEqual(bundle.competition_submission_scope_status, "NOT_SUBMISSION_CLEARED")
        track_a_train._assert_verified_bundle(bundle, allowed_scope="LOCAL_RESEARCH_ONLY")
        with self.assertRaises(PermissionError):
            track_a_train._assert_verified_bundle(bundle)


class B03Data02OutputTests(unittest.TestCase):
    def test_authenticated_loader_does_not_use_pandas_full_train_read(self) -> None:
        real_read_csv = pd.read_csv

        def guarded_read_csv(filepath, *args, **kwargs):
            if Path(filepath).resolve() == data02.TRAIN_PATH.resolve():
                raise AssertionError("official train.csv must not be opened as a pandas full table")
            return real_read_csv(filepath, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch.object(
            pd, "read_csv", new=guarded_read_csv
        ):
            access_log = Path(directory) / "dev_only_access_log.jsonl"
            dev = data02.load_authenticated_dev_with_folds(access_log)
            self.assertEqual(len(dev), 2159)
            events = [json.loads(line) for line in access_log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(events), 1)
            self.assertTrue(events[0]["allowed"])
            self.assertFalse(events[0]["lockbox_opened"])
        self.assertFalse((data02.PROJECT_ROOT / "data/processed/lockbox_access_log.jsonl").exists())

    def test_filtered_loader_never_materializes_heldout_text_or_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train_path = root / "synthetic_train.csv"
            rows = []
            split_rows = []
            expected_rows = []
            for index, label in enumerate(CANONICAL_LABELS):
                identifier = f"dev-{index:02d}"
                prompt_id = f"dev-prompt-{index:02d}"
                text = f'Dev text {index}, with a "quoted" field'
                if index == 0:
                    text += ", comma and\nan embedded newline"
                rows.append([identifier, prompt_id, text, label])
                split_rows.append(
                    {"id": identifier, "prompt_id": prompt_id, "partition": "dev", "dev_fold": 0}
                )
                expected_rows.append([identifier, prompt_id, text, label])
            heldout_text = 'LOCKBOX_TEXT_SENTINEL, "quoted"\nand newline'
            heldout_model = "LOCKBOX_MODEL_SENTINEL"
            rows.append(["heldout-00", "heldout-prompt", heldout_text, heldout_model])
            split_rows.append(
                {"id": "heldout-00", "prompt_id": "heldout-prompt", "partition": "prospective_lockbox", "dev_fold": -1}
            )
            with train_path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle, lineterminator="\n")
                writer.writerow(["id", "prompt_id", "text", "model"])
                writer.writerows(rows)
            split = pd.DataFrame(split_rows)
            manifest = {"input_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(), "dev_rows": len(expected_rows)}
            materialized_fields = []
            real_materialize = csv_utils._materialize_csv_field

            def observe_materialized(characters):
                value = real_materialize(characters)
                materialized_fields.append(value)
                return value

            with patch.object(lockbox, "authenticate_split", return_value=(split, manifest)), patch.object(
                csv_utils, "_materialize_csv_field", side_effect=observe_materialized
            ):
                dev = lockbox.load_dev_only(
                    train_path,
                    root / "split.csv",
                    split_manifest_path=root / "split_manifest.json",
                    access_log_path=root / "dev_only_access_log.jsonl",
                )
            expected = pd.DataFrame(expected_rows, columns=["id", "prompt_id", "text", "model"], dtype=str)
            pd.testing.assert_frame_equal(dev, expected)
            self.assertNotIn(heldout_text, materialized_fields)
            self.assertNotIn(heldout_model, materialized_fields)
            self.assertIn(expected_rows[0][2], materialized_fields)
            access = json.loads((root / "dev_only_access_log.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertTrue(access["allowed"])
            self.assertFalse(access["lockbox_opened"])

    def test_saved_runs_have_d0_parity_and_d1_cold_start_parity(self) -> None:
        metrics_paths = {
            exp_id: data02.ARTIFACTS_ROOT / f"{exp_id}_metrics.json"
            for exp_id in data02.EXPERIMENTS
        }
        for exp_id, path in metrics_paths.items():
            self.assertTrue(path.is_file(), f"missing completed metrics artifact for {exp_id}")
            metrics = json.loads(path.read_text(encoding="utf-8"))
            self.assertIn("per_fold_balanced_accuracy", metrics)
            self.assertEqual(len(metrics["per_class_recall"]), 18)
            self.assertEqual(len(metrics["confusion_matrix_18"]), 18)
        d0_metrics = json.loads(metrics_paths["D0_b03_official"].read_text(encoding="utf-8"))
        self.assertTrue(d0_metrics["r04_d0_parity_check"]["passed"])
        self.assertLess(d0_metrics["r04_d0_parity_check"]["max_abs_probability_difference"], 1e-12)
        cold = json.loads((data02.ARTIFACTS_ROOT / "b03_data02_cold_start.json").read_text(encoding="utf-8"))
        for exp_id in data02.EXPERIMENTS:
            self.assertEqual(cold[exp_id]["single_vs_batch_1v4_max_abs_diff"], 0.0)
            self.assertLess(cold[exp_id]["loaded_artifact_vs_oof_max_abs_diff"], 1e-12)
        for exp_id in data02.EXPERIMENTS:
            oof_path = data02.RUN_ROOT / exp_id / "oof.parquet"
            self.assertTrue(oof_path.is_file())
            self.assertNotIn("text", pd.read_parquet(oof_path, engine="pyarrow").columns)
            for fold in range(5):
                fold_dir = data02.RUN_ROOT / exp_id / f"fold_{fold}"
                report = json.loads((fold_dir / "fold_report.json").read_text(encoding="utf-8"))
                artifact_manifest = json.loads((fold_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(report["training_scope"], "LOCAL_RESEARCH_ONLY")
                self.assertEqual(report["competition_submission_scope_status"], "NOT_SUBMISSION_CLEARED")
                self.assertIn("fold_report.json", artifact_manifest["files"])
                actual = hashlib.sha256((fold_dir / "fold_report.json").read_bytes()).hexdigest()
                self.assertEqual(actual, artifact_manifest["files"]["fold_report.json"]["sha256"])

        bootstrap = json.loads(
            (data02.ARTIFACTS_ROOT / "b03_data02_bootstrap_pairs.json").read_text(encoding="utf-8")
        )
        primary = bootstrap["D1_b03_pub_w05__vs__D0_b03_official"]
        self.assertEqual(primary["balanced_accuracy"]["first"],
                         json.loads(metrics_paths["D1_b03_pub_w05"].read_text(encoding="utf-8"))["pooled_balanced_accuracy"])
        self.assertEqual(primary["balanced_accuracy"]["second"], d0_metrics["pooled_balanced_accuracy"])
        for exp_id, expected_external, expected_ratio in (
            ("D1_b03_pub_w05", 0.5, 2.0),
            ("D1_b03_pub_w10", 1.0, 1.0),
        ):
            for fold in range(5):
                report = json.loads(
                    (data02.RUN_ROOT / exp_id / f"fold_{fold}" / "fold_report.json").read_text(encoding="utf-8")
                )
                self.assertEqual(report["training_row_counts"]["external_train_rows"], 2466)
                self.assertEqual(report["domain_weights"]["external_weight"], expected_external)
                ratios = [
                    report["sample_weight_contract"]["per_class_effective_weight_stats"][label][
                        "official_to_external_effective_row_weight_ratio"
                    ]
                    for label in report["sample_weight_contract"]["per_class_effective_weight_stats"]
                ]
                self.assertTrue(all(abs(value - expected_ratio) < 1e-12 for value in ratios))

    def test_saved_oof_and_all_model_states_embed_scope_metadata(self) -> None:
        migration = json.loads(
            (data02.ARTIFACTS_ROOT / "b03_data02_scope_metadata_migration.json").read_text(encoding="utf-8")
        )
        self.assertTrue(migration["all_model_state_core_values_preserved"])
        self.assertTrue(migration["all_model_arrays_sha256_preserved"])
        self.assertEqual(migration["updated_fold_states"], 15)
        self.assertEqual(set(migration["oof_probability_max_abs_differences"].values()), {0.0})
        with tempfile.TemporaryDirectory() as directory:
            dev = data02.load_authenticated_dev_with_folds(Path(directory) / "dev_access.jsonl")
            for exp_id in data02.EXPERIMENTS:
                oof_path = data02.RUN_ROOT / exp_id / "oof.parquet"
                metadata = pq.read_schema(oof_path).metadata or {}
                self.assertEqual(metadata[b"training_scope"], b"LOCAL_RESEARCH_ONLY")
                self.assertEqual(
                    metadata[b"competition_submission_scope_status"], b"NOT_SUBMISSION_CLEARED"
                )
                oof = pd.read_parquet(oof_path, engine="pyarrow")
                self.assertNotIn("text", oof.columns)
                check = data02._cold_start_experiment(exp_id, dev, oof)
                self.assertEqual(check["single_vs_batch_1v4_max_abs_diff"], 0.0)
                self.assertEqual(check["loaded_artifact_vs_oof_max_abs_diff"], 0.0)
                for fold in range(5):
                    state = json.loads(
                        (data02.RUN_ROOT / exp_id / f"fold_{fold}" / "model_state.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(state["training_scope"], "LOCAL_RESEARCH_ONLY")
                    self.assertEqual(
                        state["competition_submission_scope_status"], "NOT_SUBMISSION_CLEARED"
                    )


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
