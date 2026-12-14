"""Tiny offline contract tests for R06A E4/E5 innovation code."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r06a import modal_r06a_innov_e4_e5 as experiment


class R06AInnovE4E5Tests(unittest.TestCase):
    def test_upload_whitelist_and_m7b_uid_contract(self) -> None:
        paths = experiment._build_upload_path_list()
        validated = experiment.validate_upload_whitelist(paths)
        self.assertEqual(len(experiment.APPROVED_DATA_UPLOADS), 7)
        self.assertEqual(set(path.relative_to(experiment.PROJECT_ROOT).as_posix() for path in validated if path.suffix == ".parquet" or path.suffix == ".json" or path.suffix == ".csv"), set(experiment.APPROVED_DATA_UPLOADS))
        uid = experiment._validate_m7b_uid_features()
        self.assertEqual(uid["rows"], 4133)
        self.assertEqual(uid["unique_ids"], 4133)
        self.assertEqual(uid["feature_count"], 60)
        with self.assertRaises(experiment.DataContractError):
            experiment.validate_upload_whitelist(["/tmp/holdout.parquet"])

    def test_e4_hierarchical_probability_and_margin_targets(self) -> None:
        torch.manual_seed(4)
        head = experiment.E4HierarchicalHead(hidden_size=12, dropout=0.0)
        joint, family_logits, siblings = head(torch.randn(5, 12))
        self.assertEqual(tuple(family_logits.shape), (5, 6))
        self.assertTrue(torch.allclose(joint.exp().sum(dim=-1), torch.ones(5), atol=1e-6))
        (-joint[:, 0].mean()).backward()
        self.assertIsNotNone(head.family_classifier.weight.grad)
        self.assertIsNotNone(head.sibling_heads["anthropic"].weight.grad)
        labels = list(CANONICAL_LABELS)
        gemini_target = labels.index("gemini-3.6-flash")
        ordinary_target = labels.index("gpt-5.5")
        targets = torch.tensor([gemini_target, ordinary_target])
        sibling_logits = {
            "google": torch.tensor([[0.0, 1.0, 2.0, 3.0], [4.0, 3.0, 2.0, 1.0]]),
            "openai": torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0, 5.0]]),
        }
        margin = experiment.sibling_margin_per_row(sibling_logits, targets)
        self.assertGreater(float(margin[0]), 0.0)
        self.assertEqual(float(margin[1]), 0.0)

    def test_e5_span_mask_short_text_and_zero_init_uid_fusion(self) -> None:
        torch.manual_seed(6)
        pooler = experiment.SpanAttentionPooler(hidden_size=8, attention_size=4, spans=8)
        hidden = [torch.randn(2, 5, 8) for _ in range(4)]
        attention = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]])
        special = torch.tensor([[1, 0, 0, 0, 1], [1, 1, 1, 1, 1]])
        pooled, span_valid = pooler(hidden, attention, special)
        self.assertEqual(tuple(pooled.shape), (2, 8))
        self.assertEqual(int(span_valid[0].sum()), 3)
        self.assertEqual(int(span_valid[1].sum()), 2)
        self.assertTrue(torch.isfinite(pooled).all())

        fusion = experiment.E5SpanClassifier(hidden_size=8, use_uid=True)
        h_bar = torch.randn(3, 8)
        uid = torch.randn(3, 60, dtype=torch.float64)
        fused = fusion.fuse(h_bar, uid)
        self.assertTrue(torch.equal(fused, h_bar))

    def test_uid_standardizer_uses_train_rows_only(self) -> None:
        values = np.vstack([np.ones(60), np.full(60, 3.0), np.full(60, 100.0)]).astype(np.float64)
        mu, sigma = experiment.fit_uid_standardizer(values, [0, 1])
        np.testing.assert_array_equal(mu, np.full(60, 2.0))
        np.testing.assert_array_equal(sigma, np.full(60, 1.0))

    def test_h4_class_mass_weights(self) -> None:
        labels = [label for label in CANONICAL_LABELS for _ in range(3)]
        external = [flag for _label in CANONICAL_LABELS for flag in (False, True, True)]
        incomplete = [flag for _label in CANONICAL_LABELS for flag in (False, False, True)]
        weights = experiment.compute_h4_weights(labels, external, incomplete)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=12)
        for index in range(len(CANONICAL_LABELS)):
            official, p1, p2 = weights[index * 3 : index * 3 + 3]
            self.assertAlmostEqual(float(p1 / p2), 2.0, places=12)
            self.assertAlmostEqual(float(official / (p1 + p2)), 2.0, places=12)

    @staticmethod
    def _synthetic_oof() -> tuple[pd.DataFrame, pd.DataFrame]:
        records = []
        for prompt in range(50):
            for label_index, label in enumerate(CANONICAL_LABELS):
                records.append({
                    "id": f"synthetic-{prompt:02d}-{label_index:02d}",
                    "prompt_id": f"prompt-{prompt:02d}",
                    "model": label,
                    "r06_dev_fold": prompt % 5,
                })
        truth = pd.DataFrame(records)
        probabilities = np.full((len(truth), len(CANONICAL_LABELS)), 0.2 / (len(CANONICAL_LABELS) - 1), dtype=np.float64)
        probabilities[np.arange(len(truth)), [CANONICAL_LABELS.index(label) for label in truth["model"]]] = 0.8
        oof = truth.copy()
        for index, label in enumerate(CANONICAL_LABELS):
            oof[f"prob_{label}"] = probabilities[:, index]
        oof["pred_model"] = [CANONICAL_LABELS[index] for index in probabilities.argmax(axis=1)]
        return truth, oof

    def test_analysis_smoke_uses_bare_canonical_probability_columns(self) -> None:
        truth, baseline = self._synthetic_oof()
        files: dict[str, bytes] = {}
        import pyarrow as pa
        import pyarrow.parquet as pq

        for arm in experiment.EXPERIMENT_IDS:
            output = pa.BufferOutputStream()
            table = pa.Table.from_pandas(baseline, preserve_index=False)
            metadata = {key.encode("ascii"): value.encode("ascii") for key, value in experiment._scope_metadata().items()}
            pq.write_table(table.replace_schema_metadata(metadata), output)
            files[f"runs/NTL-R06A/{arm}/oof.parquet"] = output.getvalue().to_pybytes()
        summary, metrics_csv, bootstrap_csv = experiment._analyze_compact_outputs(
            files,
            truth_df=truth,
            comparison_oofs={"B03_D2": baseline, "E1b_H4": baseline},
            bootstrap_resamples=2,
        )
        self.assertEqual(summary["analysis_contract"]["evaluate_predictions_probability_columns"], ["id", *CANONICAL_LABELS])
        self.assertEqual(len(summary["paired_prompt_cluster_bootstrap"]), 8)
        self.assertIn("gemini_flash_mean_recall", metrics_csv)
        self.assertIn("E5_span_uid_fusion_vs_E1b_H4", bootstrap_csv)

    def test_cost_ledger_preserves_schema_and_appends_jobs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ledger_path = root / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
            ledger_path.parent.mkdir(parents=True)
            original = {
                "format_version": "modal_cost_ledger_v1",
                "pricing_usd_per_hour": {"L40S": 1.99},
                "rotation_policy": {"initial_profile": "modal_new_01"},
                "profiles": {"modal_new_01": {"status": "ACTIVE"}},
                "jobs": [{"job_id": "existing"}],
                "runs": [{"run_id": "legacy"}],
                "extra_top_level_key": {"keep": True},
                "updated_at_iso": "2026-12-10T00:00:00Z",
            }
            ledger_path.write_text(json.dumps(original), encoding="utf-8")
            with patch.object(experiment, "PROJECT_ROOT", root):
                experiment._write_cost_ledger(
                    started_at_utc="2026-12-10T00:00:00Z",
                    completed_at_utc="2026-12-10T00:01:00Z",
                    cache_result={"wall_seconds": 1.0},
                    gpu_results=[{"gpu_invocation_wall_seconds": 60.0}],
                )
            updated = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(set(updated), set(original))
            for key, value in original.items():
                if key not in {"jobs"}:
                    self.assertEqual(updated[key], value)
            self.assertEqual(len(updated["jobs"]), 2)
            self.assertEqual(updated["jobs"][0], {"job_id": "existing"})
            self.assertEqual(updated["jobs"][1]["gpu_type"], "L40S")

    def test_offline_manifest_contract(self) -> None:
        manifest = experiment.dry_run_manifest()
        self.assertEqual(manifest["app"], "whatsllm-r06a-innov-e4-e5-l40s")
        self.assertEqual(len(manifest["approved_data_uploads"]), 7)
        self.assertTrue(manifest["no_local_training_or_inference"])


if __name__ == "__main__":
    unittest.main()
