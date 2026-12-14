"""Fidelity, quarantine, conservation, and determinism checks for Track B."""

from __future__ import annotations

import builtins
import csv
import hashlib
import importlib
import io
import json
import os
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from whatsllm.experiments.r05b_data01 import track_b_prompt_bank as track_b
from whatsllm.schema import CANONICAL_LABELS


ROOT = track_b.PROJECT_ROOT
OUTPUT_DIR = track_b.OUTPUT_DIR


def _read_jsonl(payload: bytes) -> list[dict[str, Any]]:
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]


def _read_csv(payload: bytes) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8"), newline=""))
    return list(reader.fieldnames or []), list(reader)


class TrackBPromptBankTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.context = track_b.load_source_context()
        cls.outputs = track_b.build_artifacts(cls.context)
        cls.manifest = json.loads(cls.outputs["prompt_bank_manifest.json"].decode("utf-8"))
        cls.inventory = _read_jsonl(cls.outputs["prompt_inventory.jsonl"])

    def test_conservation_equations(self) -> None:
        recovery = self.manifest["conservation"]
        self.assertEqual(
            recovery["recovered_verbatim"] + recovery["partial"] + recovery["missing"],
            recovery["total_source_prompts"],
        )
        self.assertEqual(
            recovery["candidate"]
            + recovery["duplicate_secondary"]
            + recovery["quarantined"]
            + recovery["unrecoverable"],
            recovery["total_source_prompts"],
        )
        self.assertTrue(recovery["recovery_equation_passes"])
        self.assertTrue(recovery["disposition_equation_passes"])
        counts = self.manifest["prompt_recovery_counts"]
        self.assertEqual(counts["missing_prompts_csv_row_count"], counts["PARTIAL"] + counts["MISSING_ORIGINAL_PROMPT"])

    def test_verbatim_byte_fidelity_against_csv_and_parquet(self) -> None:
        prompt_by_index = {
            int(row.get("source_row_index", index)): row
            for index, row in enumerate(self.context.prompt_rows)
        }
        passage_by_id: dict[str, list[dict[str, Any]]] = {}
        for row in self.context.passage_rows:
            prompt_id = str(row.get("prompt_id"))
            passage_by_id.setdefault(prompt_id, []).append(row)
        sample = sorted(
            (record for record in self.inventory if record["prompt_recovery_status"] == "RECOVERED_VERBATIM"),
            key=lambda record: track_b._hash_text(record["canonical_prompt_id"]),
        )[:32]
        self.assertTrue(sample, "deterministic fidelity sample is empty")
        for record in sample:
            source_row = prompt_by_index[int(record["source_row_index"])]
            expected = source_row.get("prompt")
            self.assertIsInstance(expected, str, "sampled source prompt is not a string")
            expected_bytes = expected.encode("utf-8")
            self.assertEqual(record["exact_prompt_sha256"], hashlib.sha256(expected_bytes).hexdigest())
            self.assertEqual(record["char_len"], len(expected))
            matches = passage_by_id.get(str(record["source_prompt_id"]), [])
            self.assertTrue(matches, "sampled prompt has no Parquet rows")
            for passage in matches:
                passage_prompt = passage.get("prompt")
                self.assertIsInstance(passage_prompt, str, "sampled Parquet prompt is not a string")
                self.assertTrue(
                    passage_prompt.encode("utf-8") == expected_bytes,
                    "sampled prompts differ byte-for-byte; prompt contents are intentionally omitted from failures",
                )
            if record["user_prompt"] is not None:
                self.assertTrue(
                    record["user_prompt"].encode("utf-8") == expected_bytes,
                    "inventory altered or truncated a sampled prompt; prompt contents are intentionally omitted",
                )
                self.assertEqual(
                    record["normalized_prompt_sha256"],
                    track_b._hash_text(track_b._normalize_text(expected)),
                )

    def test_coverage_matrix_is_exactly_18_labels_and_conserves_rows(self) -> None:
        columns, rows = _read_csv(self.outputs["prompt_missing_model_matrix.csv"])
        status_columns = [column for column in columns if column.startswith("status_")]
        self.assertEqual(status_columns, [f"status_{label}" for label in CANONICAL_LABELS])
        allowed = {"PRESENT_UNVERIFIED", "PRESENT_QUARANTINED", "MISSING_NOT_GENERATED"}
        present_cells = 0
        for row in rows:
            for label in CANONICAL_LABELS:
                status = row[f"status_{label}"]
                self.assertIn(status, allowed)
                if status != "MISSING_NOT_GENERATED":
                    present_cells += 1
        self.assertEqual(present_cells, 20503)
        self.assertEqual(self.manifest["coverage"]["missing_model_cells"], 44981)
        self.assertEqual(self.manifest["coverage"]["present_unverified_cells"] + self.manifest["coverage"]["present_quarantined_cells"], 20503)
        for record in self.inventory:
            missing_models = set(record["missing_models"])
            self.assertTrue(missing_models.issubset(set(CANONICAL_LABELS)))
            self.assertEqual(set(record["coverage_status_by_model"]), set(CANONICAL_LABELS))
            for status in record["coverage_status_by_model"].values():
                self.assertIn(status, {"PRESENT_UNTAMPERED", "PRESENT_QUARANTINED", "MISSING_NOT_GENERATED"})
        self.assertTrue(self.manifest["coverage"]["present_cell_conservation_passes"])
        word_scan = self.manifest["source_structure_audit"]["prompt_text_scan"]
        self.assertEqual(word_scan["records_scanned"], 3638)
        self.assertEqual(word_scan["prompts_with_explicit_word_target"], 3638)
        self.assertEqual(word_scan["template_placeholder_prompt_count"], 0)
        self.assertEqual(word_scan["role_serialization_marker_prompt_count"], 0)

    def test_quarantine_withholding_and_no_raw_text_in_indexes(self) -> None:
        quarantined = {
            record["canonical_prompt_id"]: record
            for record in self.inventory
            if record["quarantine_status"] != "NOT_QUARANTINED_BY_CHECKED_SOURCES"
        }
        for canonical_id, record in quarantined.items():
            self.assertIsNone(record["user_prompt"], f"quarantined record {canonical_id} exposed prompt text")
            self.assertEqual(record["raw_text_withheld_reason"], track_b.WITHHELD_REASON)
        future = _read_jsonl(self.outputs["future_collection_plan.jsonl"])
        future_ids = {record["canonical_prompt_id"] for record in future}
        self.assertTrue(future_ids.isdisjoint(quarantined))
        for record in future:
            self.assertTrue(set(record["missing_target_models"]).issubset(set(CANONICAL_LABELS)))
        future_hashes = [record["normalized_prompt_sha256"] for record in future]
        self.assertEqual(len(future_hashes), len(set(future_hashes)))

        privacy_files = (
            "prompt_inventory_index.csv",
            "prompt_missing_model_matrix.csv",
            "quarantine_prompt_index.csv",
            "duplicate_prompt_groups.csv",
            "prompt_bank_manifest.json",
        )
        payloads = {name: self.outputs[name] for name in privacy_files}
        raw_prompts = [
            row.get("prompt")
            for row in self.context.prompt_rows
            if isinstance(row.get("prompt"), str) and len(row["prompt"].encode("utf-8")) >= 32
        ]
        for name, payload in payloads.items():
            for prompt in raw_prompts:
                self.assertTrue(
                    prompt.encode("utf-8") not in payload,
                    f"raw prompt text found in privacy-protected file {name}; contents omitted",
                )
        for name in privacy_files[:-1]:
            columns, _ = _read_csv(payloads[name])
            self.assertFalse(any(column in {"prompt", "user_prompt", "text"} for column in columns))
        self.assertFalse(self.manifest["privacy"]["lockbox_plaintext_or_labels_read"])
        self.assertIsNone(self.manifest["privacy"]["quarantined_user_prompt_values"])

        quarantine_columns, quarantine_rows = _read_csv(self.outputs["quarantine_prompt_index.csv"])
        self.assertEqual(quarantine_columns, list(track_b.QUARANTINE_COLUMNS))
        self.assertIn("n_r03_quarantined_rows", quarantine_columns)
        self.assertNotIn("n_direct_official_hit_rows", quarantine_columns)
        self.assertNotIn("n_linked_quarantined_rows", quarantine_columns)
        self.assertTrue(all(row["frozen_r03_reason_scope"] == "FROZEN_R03_CORPUS_AGGREGATE_266_DIRECT_333_LINKED" for row in quarantine_rows))

    def test_loader_uses_frozen_r03_evidence_without_gate_import_or_train_open(self) -> None:
        source = Path(track_b.__file__).read_text(encoding="utf-8")
        self.assertNotIn("isolated_official_overlap_gate", source)
        self.assertNotIn("train.csv", source)
        self.assertNotIn("whatsllm.lockbox", source)

        real_import = builtins.__import__
        real_open = builtins.open
        real_io_open = io.open

        def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name in {"whatsllm.lockbox", "whatsllm.audit_public_data"}:
                raise AssertionError("Track B attempted a forbidden audit or Lockbox module import")
            return real_import(name, globals, locals, fromlist, level)

        def guarded_open(file, *args, **kwargs):
            try:
                candidate = os.fspath(file)
            except TypeError:
                candidate = ""
            if isinstance(candidate, str) and Path(candidate).name == "train.csv":
                raise AssertionError("Track B attempted to open the protected official CSV")
            return real_open(file, *args, **kwargs)

        def guarded_io_open(file, *args, **kwargs):
            try:
                candidate = os.fspath(file)
            except TypeError:
                candidate = ""
            if isinstance(candidate, str) and Path(candidate).name == "train.csv":
                raise AssertionError("Track B attempted to open the protected official CSV")
            return real_io_open(file, *args, **kwargs)

        with (
            mock.patch("builtins.__import__", side_effect=guarded_import),
            mock.patch("builtins.open", side_effect=guarded_open),
            mock.patch("io.open", side_effect=guarded_io_open),
        ):
            reloaded = importlib.reload(track_b)
            context = reloaded.load_source_context()
        self.assertEqual(context.frozen_r03_counts["n_rows_quarantined"], 599)
        self.assertEqual(context.frozen_r03_counts["n_groups_quarantined"], 107)
        self.assertEqual(context.frozen_r03_counts["n_direct_official_hits"], 266)
        self.assertEqual(context.frozen_r03_counts["n_linked_official_quarantined"], 333)

    def test_synthetic_recovery_duplicate_conflict_and_quarantine_injection(self) -> None:
        prompts = [
            {"block": "claude_5models", "prompt_id": "missing", "domain": "d", "topic": "t", "prompt": ""},
            {"block": "claude_5models", "prompt_id": "dup-a", "domain": "d", "topic": "t", "prompt": "A compact synthetic prompt."},
            {"block": "claude_5models", "prompt_id": "dup-b", "domain": "d", "topic": "t", "prompt": "A compact synthetic prompt."},
            {"block": "other_13models", "prompt_id": "conflict", "domain": "d", "topic": "t", "prompt": "Conflict variant alpha."},
            {"block": "other_13models", "prompt_id": "conflict", "domain": "d", "topic": "t", "prompt": "Conflict variant beta."},
            {"block": "claude_5models", "prompt_id": "quarantined", "domain": "d", "topic": "t", "prompt": "Synthetic quarantined prompt."},
        ]
        passages = [
            {"prompt_id": "dup-a", "model": "claude-fable-5", "block": "claude_5models", "prompt": prompts[1]["prompt"], "text": "response-a", "in_tokens": 1, "out_tokens": 2, "think_tokens": 0},
            {"prompt_id": "dup-b", "model": "claude-fable-5", "block": "claude_5models", "prompt": prompts[2]["prompt"], "text": "response-b", "in_tokens": 1, "out_tokens": 2, "think_tokens": 0},
            {"prompt_id": "quarantined", "model": "claude-fable-5", "block": "claude_5models", "prompt": prompts[5]["prompt"], "text": "response-q", "in_tokens": 1, "out_tokens": 2, "think_tokens": 0},
        ]
        quarantine_hash = track_b._hash_text("ntl_18model_corpus::row-00000002")
        outputs = track_b.build_artifacts_from_rows(
            prompts,
            passages,
            quarantined_row_hashes={quarantine_hash},
        )
        missing_columns, missing_rows = _read_csv(outputs["missing_prompts.csv"])
        self.assertEqual(missing_columns, list(track_b.MISSING_COLUMNS))
        self.assertTrue(any(row["source_prompt_id"] == "missing" and row["prompt_recovery_status"] == "MISSING_ORIGINAL_PROMPT" for row in missing_rows))
        self.assertTrue(any(row["source_prompt_id"] == "conflict" and row["prompt_recovery_status"] == "PARTIAL" for row in missing_rows))

        duplicate_columns, duplicate_rows = _read_csv(outputs["duplicate_prompt_groups.csv"])
        self.assertEqual(duplicate_columns, list(track_b.DUPLICATE_COLUMNS))
        duplicate_kinds = {row["duplicate_kind"] for row in duplicate_rows}
        self.assertIn("EXACT_DUPLICATE", duplicate_kinds)
        self.assertIn("NORMALIZED_DUPLICATE", duplicate_kinds)
        self.assertIn("SAME_PROMPT_MULTIPLE_IDS", duplicate_kinds)
        self.assertIn("SAME_ID_DIFFERENT_PROMPT_CONFLICT", duplicate_kinds)

        inventory = _read_jsonl(outputs["prompt_inventory.jsonl"])
        quarantined_record = next(row for row in inventory if row["source_prompt_id"] == "quarantined")
        self.assertIsNone(quarantined_record["user_prompt"])
        self.assertEqual(quarantined_record["raw_text_withheld_reason"], track_b.WITHHELD_REASON)
        self.assertEqual(quarantined_record["coverage_status_by_model"]["claude-fable-5"], "PRESENT_QUARANTINED")
        future_ids = {row["source_prompt_id"] for row in _read_jsonl(outputs["future_collection_plan.jsonl"])}
        self.assertNotIn("quarantined", future_ids)
        manifest = json.loads(outputs["prompt_bank_manifest.json"].decode("utf-8"))
        counts = manifest["conservation"]
        self.assertEqual(counts["recovered_verbatim"] + counts["partial"] + counts["missing"], counts["total_source_prompts"])
        self.assertEqual(counts["candidate"] + counts["duplicate_secondary"] + counts["quarantined"] + counts["unrecoverable"], counts["total_source_prompts"])

    def test_singleton_partial_prompt_is_not_a_collection_candidate(self) -> None:
        prompt = {
            "block": "claude_5models",
            "prompt_id": "csv-only-partial",
            "domain": "synthetic",
            "topic": "recovery",
            "prompt": "Synthetic CSV-only partial prompt.",
        }
        outputs = track_b.build_artifacts_from_rows([prompt], [])
        inventory = _read_jsonl(outputs["prompt_inventory.jsonl"])
        self.assertEqual(len(inventory), 1)
        self.assertEqual(inventory[0]["prompt_recovery_status"], "PARTIAL")
        self.assertEqual(inventory[0]["disposition"], "INCOMPLETE_RECOVERY_NOT_CANDIDATE")
        self.assertEqual(_read_jsonl(outputs["future_collection_plan.jsonl"]), [])
        _, missing_rows = _read_csv(outputs["missing_prompts.csv"])
        self.assertEqual(len(missing_rows), 1)
        self.assertEqual(missing_rows[0]["source_prompt_id"], "csv-only-partial")
        self.assertEqual(missing_rows[0]["prompt_recovery_status"], "PARTIAL")
        manifest = json.loads(outputs["prompt_bank_manifest.json"].decode("utf-8"))
        conservation = manifest["conservation"]
        self.assertEqual(conservation["partial"], 1)
        self.assertEqual(conservation["candidate"], 0)
        self.assertEqual(conservation["unrecoverable"], 1)
        self.assertEqual(conservation["total_source_prompts"], 1)
        self.assertTrue(conservation["recovery_equation_passes"])
        self.assertTrue(conservation["disposition_equation_passes"])

    def test_all_ten_output_file_hashes_repeat_exactly(self) -> None:
        first = track_b.build_artifacts(self.context)
        second = track_b.build_artifacts(self.context)
        self.assertEqual(set(first), set(track_b.OUTPUT_FILENAMES))
        self.assertEqual(track_b._sha256_map(first), track_b._sha256_map(second))
        self.assertEqual(first, second)
        self.assertEqual(set(path.name for path in OUTPUT_DIR.iterdir()), set(track_b.OUTPUT_FILENAMES))
        for name in track_b.OUTPUT_FILENAMES:
            self.assertEqual((OUTPUT_DIR / name).read_bytes(), first[name], f"written output differs: {name}")


if __name__ == "__main__":
    unittest.main()
