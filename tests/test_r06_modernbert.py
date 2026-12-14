"""Offline contract tests for the R06 Modal ModernBERT L4 runner.

These tests exercise deterministic metadata, weights, and whitelist logic only.
They never load a model, open a Modal session, or execute a training loop.
"""

from __future__ import annotations

import io
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from whatsllm.experiments.r06 import modal_r06_modernbert as runner
from whatsllm.schema import CANONICAL_LABELS, DataContractError


class R06ModalModernBertTests(unittest.TestCase):
    def test_whitelist_hashes_dev50_shape_and_split_binding(self) -> None:
        manifest = runner.validate_upload_whitelist(runner.ALLOWED_UPLOAD_FILES)
        self.assertEqual(set(manifest["sha256"]), set(runner.ALLOWED_UPLOAD_FILES))
        self.assertEqual(manifest["dev50_projection"]["rows"], 900)
        self.assertEqual(manifest["dev50_projection"]["prompts"], 50)
        self.assertEqual(
            manifest["dev50_projection"]["r06_split_sha256"],
            "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00",
        )

    def test_whitelist_rejects_forbidden_and_unlisted_paths(self) -> None:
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
        for value in rejected:
            with self.subTest(path=value):
                with self.assertRaises(DataContractError):
                    runner.validate_upload_whitelist([value])

    def test_d2_class_mass_weights_preserve_exact_two_to_one_ratio(self) -> None:
        labels: list[str] = []
        external_flags: list[bool] = []
        for label in CANONICAL_LABELS:
            labels.extend([label] * 4)
            external_flags.extend([False] * 4)
            labels.append(label)
            external_flags.append(True)

        weights, report = runner.compute_sample_weights(labels, external_flags, 2.0)
        label_array = np.asarray(labels, dtype=object)
        flag_array = np.asarray(external_flags, dtype=bool)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=12)
        self.assertLess(report["max_absolute_class_mass_deviation"], 1e-12)
        for label in CANONICAL_LABELS:
            selected = label_array == label
            official_mass = float(weights[selected & ~flag_array].sum(dtype=np.float64))
            external_mass = float(weights[selected & flag_array].sum(dtype=np.float64))
            self.assertAlmostEqual(official_mass / external_mass, 2.0, places=12)

    def test_modal_functions_use_single_use_instant_release_resources(self) -> None:
        expected_release = {
            "single_use_containers": True,
            "min_containers": 0,
            "scaledown_window": 2,
            "max_containers": 1,
        }
        self.assertEqual(runner.RELEASE_CONFIG, expected_release)
        self.assertEqual(
            runner.CACHE_FUNCTION_CONFIG,
            {"cpu": 2.0, "memory": 4096, "timeout": 600, **expected_release},
        )
        self.assertEqual(
            runner.GPU_FUNCTION_CONFIG,
            {"gpu": "L4", "cpu": 4.0, "memory": 16384, "timeout": 1800, **expected_release},
        )

    def test_oof_scope_metadata_and_npz_are_non_pickle(self) -> None:
        frame = pd.DataFrame(
            {
                "id": ["dev-1", "dev-2"],
                "prompt_id": ["prompt-a", "prompt-b"],
                "model": [CANONICAL_LABELS[0], CANONICAL_LABELS[1]],
                "fold": [0, 1],
                "pred_model": [CANONICAL_LABELS[0], CANONICAL_LABELS[1]],
            }
        )
        parquet_bytes = runner.serialize_oof_parquet(frame)
        table = pq.read_table(io.BytesIO(parquet_bytes))
        metadata = table.schema.metadata or {}
        self.assertEqual(metadata[b"training_scope"], b"LOCAL_RESEARCH_ONLY")
        self.assertEqual(metadata[b"competition_submission_scope_status"], b"NOT_SUBMISSION_CLEARED")
        self.assertEqual(
            metadata[b"r06_split_sha256"],
            b"2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00",
        )
        self.assertEqual(metadata[b"execution_backend"], b"modal_l4_cuda_bf16")

        npz_bytes = runner.serialize_predictions_npz(
            ["id-α", "id-β"],
            np.asarray([[0.1, 0.9], [0.8, 0.2]], dtype=np.float64),
            np.asarray([[0.0, 2.0], [2.0, 0.0]], dtype=np.float64),
        )
        with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as predictions:
            self.assertEqual(predictions["ids"].dtype.kind, "U")
            self.assertEqual(predictions["ids"].tolist(), ["id-α", "id-β"])
            self.assertEqual(predictions["probabilities"].shape, (2, 2))

    def test_volume_fold_reuse_requires_matching_recorded_hashes_and_scope(self) -> None:
        checkpoint_bytes = b"cpu-float32-checkpoint-placeholder"
        predictions_bytes = b"non-pickle-npz-placeholder"
        report = {
            **runner._scope_metadata(),
            "experiment_id": "R06_D0_modernbert_official_l4",
            "fold": 0,
            "checkpoint_dtype": "float32",
            "base_model_revision": runner.MODEL_REVISION,
            "base_model_safetensors_sha256": runner.MODEL_SHA256,
            "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
            "predictions_sha256": hashlib.sha256(predictions_bytes).hexdigest(),
            "wall_seconds": 123.5,
        }
        report_bytes = json.dumps(report, sort_keys=True).encode("utf-8")
        file_payloads = {
            "checkpoint.pt": checkpoint_bytes,
            "predictions.npz": predictions_bytes,
            "fold_report.json": report_bytes,
        }
        manifest = {
            **runner._scope_metadata(),
            "experiment_id": report["experiment_id"],
            "fold": 0,
            "checkpoint_dtype": "float32",
            "base_model_revision": runner.MODEL_REVISION,
            "base_model_safetensors_sha256": runner.MODEL_SHA256,
            "files": {
                name: {
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "size_bytes": len(payload),
                }
                for name, payload in file_payloads.items()
            },
        }

        validated = runner.validate_volume_fold_artifact_contract(
            manifest,
            experiment_id=report["experiment_id"],
            fold=0,
            checkpoint_bytes=checkpoint_bytes,
            predictions_bytes=predictions_bytes,
            report_bytes=report_bytes,
        )
        self.assertEqual(validated["wall_seconds"], 123.5)

        with self.assertRaises(DataContractError):
            runner.validate_volume_fold_artifact_contract(
                manifest,
                experiment_id=report["experiment_id"],
                fold=0,
                checkpoint_bytes=checkpoint_bytes + b"tampered",
                predictions_bytes=predictions_bytes,
                report_bytes=report_bytes,
            )

    def test_fold0_fp32_parity_gate_uses_hardware_sound_tolerances(self) -> None:
        self.assertTrue(
            runner.fold0_fp32_parity_passes(6.6405e-05, 0.0, 0.0, 0.0)
        )
        self.assertTrue(
            runner.fold0_fp32_parity_passes(2.50842e-05, 0.0, 0.0, 0.0)
        )
        self.assertFalse(runner.fold0_fp32_parity_passes(1e-4, 0.0, 0.0, 0.0))
        self.assertFalse(runner.fold0_fp32_parity_passes(1e-5, 0.01, 0.0, 0.0))
        self.assertFalse(runner.fold0_fp32_parity_passes(1e-5, 0.0, 1e-5, 0.0))
        self.assertFalse(runner.fold0_fp32_parity_passes(None, None, None, None))

    def test_dry_run_manifest_cli_is_offline_and_clean_json(self) -> None:
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(runner.PROJECT_ROOT / "src")
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "whatsllm.experiments.r06.modal_r06_modernbert",
                "--dry-run-manifest",
            ],
            cwd=runner.PROJECT_ROOT,
            env=environment,
            check=True,
            capture_output=True,
            text=True,
        )
        manifest = json.loads(completed.stdout)
        self.assertEqual(manifest["dev50_projection"]["rows"], 900)
        self.assertEqual(manifest["dev50_projection"]["prompts"], 50)
        self.assertEqual(manifest["execution_backend"], "modal_l4_cuda_bf16")
        self.assertEqual(len(manifest["allowed_upload_files"]), 6)


if __name__ == "__main__":
    unittest.main()
