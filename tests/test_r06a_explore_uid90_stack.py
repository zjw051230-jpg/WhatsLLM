"""Synthetic offline checks for the R06A E3 upload and ensemble contracts."""
from __future__ import annotations

from pathlib import Path
import copy
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

import numpy as np

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r06a import modal_r06a_explore_uid90_stack as e3


class UploadWhitelistTests(unittest.TestCase):
    def _fixture_root(self, root: Path) -> list[Path]:
        for relative in e3.CORE_UPLOADS:
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"synthetic placeholder")
        optional = root / e3.OPTIONAL_OOF_PATHS[0]
        optional.parent.mkdir(parents=True, exist_ok=True)
        optional.write_bytes(b"optional synthetic placeholder")
        code = root / e3.CODE_UPLOAD_DIRECTORY
        code.mkdir(parents=True, exist_ok=True)
        (code / "safe_helper.py").write_text("# synthetic source\n", encoding="utf-8")
        (code / "lockbox_helper.py").write_text("# excluded source name\n", encoding="utf-8")
        return [root / item for item in e3.CORE_UPLOADS] + [optional, code]

    def test_whitelist_accepts_only_core_and_present_optional_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            paths = self._fixture_root(root)
            normalized = e3._upload_paths(paths, root=root)
            relatives = {path.relative_to(root).as_posix() for path in normalized}
            self.assertTrue(set(e3.CORE_UPLOADS).issubset(relatives))
            self.assertIn(e3.OPTIONAL_OOF_PATHS[0], relatives)
            self.assertIn("src/whatsllm/safe_helper.py", relatives)
            self.assertNotIn("src/whatsllm/lockbox_helper.py", relatives)
            with self.assertRaises(e3.DataContractError):
                e3._upload_paths([*paths, root / "data/official/train.csv"], root=root)

    def test_root_path_uses_mounted_tree_only_when_split_file_exists(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            mounted = base / "root"
            split = mounted / "research/NTL-R06/artifacts/r06_split_assignments.csv"
            split.parent.mkdir(parents=True)
            split.write_text("synthetic split path marker", encoding="utf-8")
            fallback = base / "project"
            self.assertEqual(e3._runtime_project_root(mounted, fallback), mounted)
            absent_mounted = base / "empty_root"
            self.assertEqual(e3._runtime_project_root(absent_mounted, fallback), fallback)


class LogPoolTests(unittest.TestCase):
    def test_logpool_is_normalized_and_logo_group_counts_are_exact(self) -> None:
        names = [f"G{index}" for index in range(1, 8)]
        rng = np.random.default_rng(41)
        group_logs = {}
        for name in names:
            raw = rng.normal(size=(9, len(CANONICAL_LABELS)))
            raw -= np.log(np.exp(raw).sum(axis=1, keepdims=True))
            group_logs[name] = raw
        weights = {name: 1.0 / 7 for name in names}
        probabilities = e3.logpool_group_logps(group_logs, weights)
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(9), atol=1e-12, rtol=0.0)
        specs = e3.predefined_ensemble_weights(names)
        self.assertEqual(len(specs), 11)
        self.assertEqual(len(specs["logpool_7group_equal"]), 7)
        self.assertEqual(len(specs["logpool_neural_lexical_G1_G2_G3_G4_equal"]), 4)
        self.assertEqual(len(specs["logpool_6group_no_weak_uid_equal"]), 5)
        for index in range(1, 8):
            self.assertEqual(len(specs[f"logpool_minus_G{index}"]), 6)
        self.assertEqual(len(specs["fixed_b03_modernbert_deberta_qwen4b_m7c2"]), 5)

    def test_slsqp_weights_obey_simplex_and_effective_group_constraints(self) -> None:
        rng = np.random.default_rng(12)
        n_prompts = 10
        labels = np.tile(np.arange(len(CANONICAL_LABELS)), n_prompts)
        prompt_ids = np.repeat([f"p{index}" for index in range(n_prompts)], len(CANONICAL_LABELS))
        raw = rng.normal(size=(len(labels), 7, len(CANONICAL_LABELS)))
        raw -= np.log(np.exp(raw).sum(axis=2, keepdims=True))
        solved = e3.fit_entropic_logpool_weights(raw, labels, prompt_ids)
        weights = solved["weights"]
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=7)
        self.assertGreaterEqual(float(weights.min()), 0.0)
        self.assertLessEqual(float(np.dot(weights, weights)), 1.0 / 3.0 + 1e-6)
        self.assertEqual(solved["diagnostic_tag"], e3.EXPLORATORY_DIAGNOSTIC_TAG)
        self.assertGreaterEqual(solved["effective_group_count"], 3.0 - 1e-6)


class ContractTests(unittest.TestCase):
    def test_evaluate_predictions_receives_bare_canonical_probability_names(self) -> None:
        import pandas as pd

        ids = [f"row-{index}" for index in range(len(CANONICAL_LABELS))]
        truth = pd.DataFrame({"id": ids, "model": list(CANONICAL_LABELS)})
        probabilities = np.full((len(ids), len(CANONICAL_LABELS)), 0.1 / (len(CANONICAL_LABELS) - 1))
        probabilities[np.arange(len(ids)), np.arange(len(ids))] = 0.9
        result = e3._evaluate_probs(truth, probabilities)
        self.assertEqual(result["balanced_accuracy_18"], 1.0)
        self.assertAlmostEqual(result["multi_class_log_loss"], -np.log(0.9), places=10)

    def test_cost_ledger_append_preserves_every_existing_key(self) -> None:
        original = {
            "format_version": "modal_cost_ledger_v1",
            "jobs": [{"job_id": "existing"}],
            "profiles": {"profile_a": {"status": "ACTIVE"}},
            "pricing_usd_per_hour": {"A10": 0.99},
            "custom_key": ["keep", 3],
        }
        expected = copy.deepcopy(original)
        updated = e3.append_cost_ledger_job(original, {"job_id": "new", "end_time_iso": "2026-12-10T00:00:00Z"})
        self.assertEqual(updated["jobs"][:1], expected["jobs"])
        for key, value in expected.items():
            if key != "jobs":
                self.assertEqual(updated[key], value)
        self.assertEqual(len(updated["jobs"]), 2)

    def test_dry_run_manifest_reports_missing_optional_oofs_without_failing(self) -> None:
        manifest = e3.dry_run_manifest()
        self.assertEqual(manifest["r06_split_sha256"], e3.EXPECTED_SPLIT_SHA256)
        self.assertEqual(manifest["projection_preflight"]["rows"], 900)
        self.assertEqual(manifest["projection_preflight"]["prompts"], 50)
        self.assertEqual(manifest["exploratory_meta_diagnostic_tag"], e3.EXPLORATORY_DIAGNOSTIC_TAG)
        self.assertTrue(all(value in {"present", "expect_on_volume"} for value in manifest["optional_dev50_oofs"].values()))
        self.assertTrue(manifest["no_local_model_load_or_training"])


if __name__ == "__main__":
    unittest.main()
