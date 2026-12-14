from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from whatsllm import csv_utils
from whatsllm.experiments.r06 import admission, split_and_loader
from whatsllm.schema import CANONICAL_LABELS


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASHES = {
    "research/NTL-R03/artifacts/split_assignments.csv": "7257ae846d2b820be42028cd8ac0538860f5613e0bc1c65a705a338b4e550503",
    "research/NTL-R03/artifacts/public_data_admission_manifest.json": "8e8b23d61d028c934cadc633cad96bca7e59e3bce9e8eceed4e823eca5d64617",
    "data/curated/NTL-R05B-DATA01/admission_manifest.json": "7546d6348191108c0f733d7e4e0d7ae033b56e51a0b8e54a961fec0eb2d1d5d9",
    "data/curated/NTL-R05B-DATA02/admission_manifest_data02_research.json": "524d5ba374624139bbecf828c9cdcaf69d1f452d9969a3715d21479907182162",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet": "e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b",
    "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet": "6318d497b96987c4efa6daffb7e5848205aa980c6af57a5a0c31d52f19d93af1",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class R06FoundationTests(unittest.TestCase):
    def test_deterministic_50_70_30_split_and_round_robin_folds(self) -> None:
        first = split_and_loader.generate_r06_split()
        first_bytes = split_and_loader.R06_SPLIT_PATH.read_bytes()
        second = split_and_loader.generate_r06_split()
        second_bytes = split_and_loader.R06_SPLIT_PATH.read_bytes()
        self.assertEqual(first_bytes, second_bytes)
        self.assertEqual(first["r06_split_sha256"], second["r06_split_sha256"])
        self.assertEqual(
            hashlib.sha256(first_bytes).hexdigest(),
            "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00",
        )
        self.assertEqual(first["prompt_counts"], {"dev_50": 50, "holdout_new": 70, "holdout_legacy": 30})
        self.assertEqual(first["row_counts"], {"dev_50": 900, "holdout_new": 1259, "holdout_legacy": 540})

        assignments = pd.read_csv(split_and_loader.R06_SPLIT_PATH, dtype={"id": str, "prompt_id": str})
        partitions = {
            part: set(assignments.loc[assignments["partition"] == part, "prompt_id"])
            for part in ("dev_50", "holdout_new", "holdout_legacy")
        }
        self.assertEqual(set(partitions["dev_50"] & partitions["holdout_new"]), set())
        self.assertEqual(set(partitions["dev_50"] & partitions["holdout_legacy"]), set())
        self.assertEqual(set(partitions["holdout_new"] & partitions["holdout_legacy"]), set())

        row_ids = {
            part: set(assignments.loc[assignments["partition"] == part, "id"])
            for part in partitions
        }
        self.assertFalse(row_ids["dev_50"] & row_ids["holdout_new"])
        self.assertFalse(row_ids["dev_50"] & row_ids["holdout_legacy"])
        self.assertFalse(row_ids["holdout_new"] & row_ids["holdout_legacy"])
        self.assertEqual(assignments.loc[assignments["partition"] != "dev_50", "r06_dev_fold"].unique().tolist(), [-1])

        with tempfile.TemporaryDirectory(prefix="r06-fold-audit-") as temp_dir:
            projection = split_and_loader.load_r06_dev_only(
                access_log_path=Path(temp_dir) / "dev50_access_log.jsonl"
            )
        self.assertEqual(set(projection["model"]), set(CANONICAL_LABELS))
        self.assertEqual(projection["prompt_id"].nunique(), 50)
        fold_input = projection.drop(columns=["r06_dev_fold"])
        summary = split_and_loader._fold_audit(fold_input, assignments)
        for fold, values in first["folds"].items():
            self.assertEqual(values["validation_prompt_count"], 10)
            self.assertEqual(values["training_prompt_count"], 40)
            self.assertEqual(summary[fold]["validation_prompts"], 10)
            self.assertEqual(summary[fold]["training_prompts"], 40)
            self.assertEqual(summary[fold]["validation_rows"], 180)
            self.assertEqual(summary[fold]["training_rows"], 720)
            self.assertGreaterEqual(min(summary[fold]["validation_class_support"].values()), 1)
            self.assertGreaterEqual(min(summary[fold]["training_class_support"].values()), 1)

    def test_streaming_loader_never_materializes_heldout_non_id_fields(self) -> None:
        split_and_loader.generate_r06_split()
        assignments, _manifest = split_and_loader._read_r06_split_and_manifest()
        dev_ids = set(assignments.loc[assignments["partition"] == "dev_50", "id"])
        holdout_ids = set(assignments.loc[assignments["partition"] != "dev_50", "id"])
        observed_masks: dict[str, tuple[bool, ...]] = {}
        original_record_reader = csv_utils._read_filtered_csv_record

        def record_reader(stream, *, capture_field, on_field):
            values = original_record_reader(
                stream, capture_field=capture_field, on_field=on_field
            )
            if values is not None and values != ["id", "prompt_id", "text", "model"]:
                # Keep only the safe row ID and a field-captured mask; never retain row text/model.
                observed_masks[str(values[0])] = tuple(value is not None for value in values)
            return values

        with tempfile.TemporaryDirectory(prefix="r06-access-") as temp_dir:
            access_log = Path(temp_dir) / "dev50_access_log.jsonl"
            with mock.patch.object(csv_utils, "_read_filtered_csv_record", side_effect=record_reader):
                projection = split_and_loader.load_r06_dev_only(access_log_path=access_log)

            self.assertEqual(len(projection), 900)
            self.assertEqual(set(projection["id"]), dev_ids)
            self.assertFalse(set(projection["id"]) & holdout_ids)
            self.assertEqual(set(observed_masks), dev_ids | holdout_ids)
            self.assertTrue(all(observed_masks[row_id] == (True, True, True, True) for row_id in dev_ids))
            self.assertTrue(
                all(observed_masks[row_id] == (True, False, False, False) for row_id in holdout_ids)
            )
            access_event = json.loads(access_log.read_text(encoding="utf-8").strip())
            self.assertEqual(access_event["n_rows_loaded"], 900)
            self.assertFalse(access_event["lockbox_opened"])
            self.assertFalse(access_event["holdout_100_opened"])

        parquet = split_and_loader.PROJECTION_PATH
        import pyarrow.parquet as pq

        metadata = pq.read_schema(parquet).metadata
        self.assertEqual(metadata[b"r06_split_sha256"].decode(), split_and_loader._sha256_file(split_and_loader.R06_SPLIT_PATH))
        self.assertEqual(metadata[b"n_dev_prompts"], b"50")
        self.assertEqual(metadata[b"holdout_100_excluded"], b"true")
        split_manifest = json.loads(split_and_loader.R06_MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(split_manifest["dev50_projection_sha256"], sha256(parquet))

    def test_p1_and_p1_p2_scoped_gate_failures_and_real_manifests(self) -> None:
        result = admission.build_r06_admission_manifests()
        self.assertEqual(result["p1_rows"], 2466)
        self.assertEqual(result["p1_prompt_groups"], 137)
        self.assertEqual(result["p2_source_rows"], 767)
        self.assertEqual(result["p2_admitted_rows"], 767)
        self.assertEqual(result["p2_excluded_rows"], 0)
        self.assertEqual(result["p2_admitted_prompt_groups"], 69)
        p2_audit = json.loads(admission.P2_AUDIT_PATH.read_text(encoding="utf-8"))
        self.assertEqual(p2_audit["duplicate_checks"]["exact_duplicate_rows_detected"], 0)
        self.assertEqual(p2_audit["duplicate_checks"]["normalized_duplicate_rows_detected"], 0)
        self.assertEqual(p2_audit["admitted_class_coverage"], 13)
        self.assertEqual(p2_audit["openai_admitted_rows"], 0)
        self.assertEqual(p2_audit["openrouter_gemini_google_ai_studio_rows"], 36)
        self.assertEqual(p2_audit["openrouter_gemini_requested_served_mismatch_rows"], 0)
        self.assertEqual(p2_audit["gemini_3_7_vertex_rows"], 69)
        self.assertTrue(all(row["requested_equals_served"] for row in p2_audit["gemini_route_breakdown"]))

        p1_manifest = admission._read_strict_json(admission.P1_MANIFEST_PATH)
        p1_p2_manifest = admission._read_strict_json(admission.P1_P2_MANIFEST_PATH)
        for manifest_path, manifest, expected_rows in (
            (admission.P1_MANIFEST_PATH, p1_manifest, 2466),
            (admission.P1_P2_MANIFEST_PATH, p1_p2_manifest, 3233),
        ):
            self.assertEqual(manifest["competition_submission_scope_status"], "NOT_SUBMISSION_CLEARED")
            with self.assertRaises(admission.R06AdmissionError):
                admission.require_r06_admitted(manifest_path)
            loaded = admission.require_r06_admitted(
                manifest_path, allowed_scope="LOCAL_RESEARCH_ONLY"
            )
            self.assertEqual(loaded.num_rows, expected_rows)

        with tempfile.TemporaryDirectory(prefix="r06-manifest-variants-") as temp_dir:
            temp = Path(temp_dir)
            missing = json.loads(json.dumps(p1_manifest))
            del missing["admission_gate_checklist"]["local_research_checklist"][
                "user_local_research_training_authorization"
            ]
            missing_path = temp / "missing.json"
            missing_path.write_text(json.dumps(missing), encoding="utf-8")
            with self.assertRaises(admission.R06AdmissionError):
                admission.require_r06_admitted(missing_path, allowed_scope="LOCAL_RESEARCH_ONLY")

            extra = json.loads(json.dumps(p1_manifest))
            extra["admission_gate_checklist"]["local_research_checklist"]["extra"] = True
            extra_path = temp / "extra.json"
            extra_path.write_text(json.dumps(extra), encoding="utf-8")
            with self.assertRaises(admission.R06AdmissionError):
                admission.require_r06_admitted(extra_path, allowed_scope="LOCAL_RESEARCH_ONLY")

            duplicate_path = temp / "duplicate.json"
            duplicate_path.write_text(
                '{"no_submission_authorized": true, "no_submission_authorized": false}',
                encoding="utf-8",
            )
            with self.assertRaises(admission.R06AdmissionError):
                admission.require_r06_admitted(duplicate_path, allowed_scope="LOCAL_RESEARCH_ONLY")

    def test_parquet_hash_decode_uses_one_snapshot_and_rejects_swapped_bytes(self) -> None:
        admission.build_r06_admission_manifests()
        real_read_bytes = Path.read_bytes
        artifact = admission.P1_SOURCE.resolve()
        read_count = 0

        def swapped_read(path: Path) -> bytes:
            nonlocal read_count
            if path.resolve() == artifact:
                read_count += 1
                return b"swapped parquet bytes"
            return real_read_bytes(path)

        with mock.patch.object(Path, "read_bytes", autospec=True, side_effect=swapped_read):
            with self.assertRaises(admission.R06AdmissionError):
                admission.require_r06_admitted(
                    admission.P1_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY"
                )
        self.assertEqual(read_count, 1)

    def test_protected_manifests_are_unchanged_and_lockbox_log_is_absent(self) -> None:
        for relative, expected in FROZEN_HASHES.items():
            self.assertEqual(sha256(ROOT / relative), expected, relative)

        r03_public = json.loads(
            (ROOT / "research/NTL-R03/artifacts/public_data_admission_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(r03_public["admitted_source_units"], 0)
        data01 = json.loads(
            (ROOT / "data/curated/NTL-R05B-DATA01/admission_manifest.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertEqual(data01["admission_status"], "ADMISSION_PENDING")
        data02 = json.loads(
            (ROOT / "data/curated/NTL-R05B-DATA02/admission_manifest_data02_research.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertFalse(data02["no_training_authorized"])
        self.assertTrue(data02["no_submission_authorized"])
        lockbox_log = ROOT / "data/processed/lockbox_access_log.jsonl"
        self.assertFalse(lockbox_log.exists())


if __name__ == "__main__":
    unittest.main()
