from __future__ import annotations

import ast
import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from whatsllm.experiments.r12.contracts import (
    ALLOWED_PHYSICAL_GPUS,
    EXCLUDED_PHYSICAL_GPUS,
    R12ContractError,
    build_source_row_weights,
    official_external_row_weights,
    parse_gpu_snapshot,
    safe_json_write,
    safe_numeric_npz_read,
    safe_numeric_npz_write,
    safe_safetensors_read,
    safe_safetensors_write,
    split_external_prompt_clusters,
    validate_a400_snapshot,
    verify_dev50_dataframe,
    verify_scientific_registry,
)
from whatsllm.schema import CANONICAL_LABELS


def _dev50_fixture() -> pd.DataFrame:
    rows = []
    for fold in range(5):
        for prompt_index in range(10):
            prompt_id = f"DEV-{fold}-{prompt_index:02d}"
            for model_index, label in enumerate(CANONICAL_LABELS):
                rows.append({
                    "id": f"devrow-{len(rows)}",
                    "prompt_id": prompt_id,
                    "text": f"dev passage {fold} {prompt_index} {model_index}",
                    "model": label,
                    "r06_dev_fold": fold,
                })
    return pd.DataFrame(rows, columns=("id", "prompt_id", "text", "model", "r06_dev_fold"))


def _a400_wide_fixture(*, missing: tuple[int, str] | None = None) -> pd.DataFrame:
    rows = []
    for prompt_index in range(400):
        prompt = f"external prompt {prompt_index}"
        row = {
            "canonical_prompt_id": f"EXT-{prompt_index:03d}",
            "exact_prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "user_prompt": prompt,
        }
        for label in CANONICAL_LABELS:
            row[label] = f"response {prompt_index} {label}"
        if missing is not None and missing[0] == prompt_index:
            row[missing[1]] = ""
        rows.append(row)
    return pd.DataFrame(rows)


class R12ContractTests(unittest.TestCase):
    def test_signed_registry_and_dev50_schema_are_pinned(self):
        root = Path(__file__).resolve().parents[1]
        registry = verify_scientific_registry(root)
        self.assertEqual(registry["experiment_id"], "NTL-R12")
        self.assertEqual(tuple(registry["canonical_labels"]), tuple(CANONICAL_LABELS))
        dev50 = pd.read_parquet(root / "data/curated/NTL-R06/r06_dev50_projection.parquet")
        verify_dev50_dataframe(dev50)
        self.assertEqual(dev50.shape, (900, 5))
        self.assertEqual(dev50["prompt_id"].nunique(), 50)

    def test_official_external_weights_and_training_multipliers_are_exact(self):
        w_official, w_external, m_official, m_external = official_external_row_weights()
        self.assertEqual(w_official, 1 / (3 * 720))
        self.assertEqual(w_external, 2 / (3 * 7200))
        self.assertAlmostEqual(m_official, 11 / 3, places=14)
        self.assertAlmostEqual(m_external, 11 / 15, places=14)
        sources = np.asarray(["official"] * 720 + ["external"] * 7200)
        weights = build_source_row_weights(sources)
        self.assertEqual(weights.shape, (7920,))
        self.assertAlmostEqual(weights.sum(), 1.0, places=14)

    def test_a400_wide_and_long_contracts_report_gaps_and_reject_duplicates(self):
        dev = _dev50_fixture()
        complete = _a400_wide_fixture()
        accepted = validate_a400_snapshot(complete, dev50=dev)
        self.assertEqual(accepted.status, "READY_A400")
        self.assertEqual(accepted.prompt_count, 400)
        self.assertEqual(accepted.normalized_cells, 7200)
        self.assertEqual(accepted.complete_prompt_count, 400)
        self.assertTrue(all(gap == 0 for gap in accepted.per_model_gaps.values()))

        incomplete = _a400_wide_fixture(missing=(17, CANONICAL_LABELS[4]))
        waiting = validate_a400_snapshot(incomplete, dev50=dev)
        self.assertEqual(waiting.status, "WAITING_A400")
        self.assertEqual(waiting.complete_prompt_count, 399)
        self.assertEqual(waiting.per_model_gaps[CANONICAL_LABELS[4]], 1)
        flagged = _a400_wide_fixture()
        flagged.loc[0, "missing_models_needed"] = '["claude-opus-4-6"]'
        flagged_report = validate_a400_snapshot(flagged, dev50=dev)
        self.assertEqual(flagged_report.status, "WAITING_A400")
        self.assertEqual(flagged_report.missing_models_needed_rows, 1)

        duplicate_prompt = pd.concat((complete, complete.iloc[[0]]), ignore_index=True)
        with self.assertRaises(R12ContractError):
            validate_a400_snapshot(duplicate_prompt, dev50=dev)

        long_rows = []
        for row in complete.to_dict(orient="records"):
            for label in CANONICAL_LABELS:
                long_rows.append({
                    "canonical_prompt_id": row["canonical_prompt_id"],
                    "exact_prompt_sha256": row["exact_prompt_sha256"],
                    "user_prompt": row["user_prompt"],
                    "model_id": label,
                    "response_text": row[label],
                })
        long_frame = pd.DataFrame(long_rows)
        long_report = validate_a400_snapshot(long_frame, dev50=dev)
        self.assertEqual(long_report.status, "READY_A400")
        with self.assertRaises(R12ContractError):
            validate_a400_snapshot(pd.concat((long_frame, long_frame.iloc[[0]]), ignore_index=True), dev50=dev)

    def test_a400_rejects_prompt_hash_and_dev50_overlap(self):
        dev = _dev50_fixture()
        data = _a400_wide_fixture()
        data.loc[0, "user_prompt"] = "changed source prompt"
        with self.assertRaises(R12ContractError):
            validate_a400_snapshot(data, dev50=dev)
        data = _a400_wide_fixture()
        data.loc[0, "canonical_prompt_id"] = dev.loc[0, "prompt_id"]
        with self.assertRaises(R12ContractError):
            validate_a400_snapshot(data, dev50=dev)

    def test_cluster_assignment_is_seeded_largest_first_and_never_splits(self):
        clusters = [[f"a{i}" for i in range(8)], [f"b{i}" for i in range(4)], [f"c{i}" for i in range(3)], ["d0"]]
        a, loads = split_external_prompt_clusters(clusters, seed=9)
        b, _ = split_external_prompt_clusters(clusters, seed=9)
        self.assertEqual(a, b)
        self.assertEqual(sum(loads.values()), 16)
        for cluster in clusters:
            self.assertEqual(len({a[item] for item in cluster}), 1)
        self.assertEqual(tuple(sorted(loads)), (0, 1, 2, 3, 4))

    def test_safe_json_and_numeric_npz_reject_unsafe_shapes(self):
        with self.subTest("numeric NPZ create-only"):
            import tempfile

            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "numeric.npz"
                safe_numeric_npz_write(path, values=np.asarray([1.0, 2.0]), labels=np.asarray([0, 1], dtype=np.int64))
                arrays = safe_numeric_npz_read(path)
                np.testing.assert_array_equal(arrays["labels"], [0, 1])
                with self.assertRaises(FileExistsError):
                    safe_numeric_npz_write(path, values=np.asarray([3.0]))
                with self.assertRaises(R12ContractError):
                    safe_numeric_npz_write(Path(temp) / "object.npz", unsafe=np.asarray([object()], dtype=object))
                tensor_path = Path(temp) / "safe.safetensors"
                safe_safetensors_write(tensor_path, {"weight": np.eye(3, dtype=np.float32)})
                np.testing.assert_array_equal(safe_safetensors_read(tensor_path)["weight"], np.eye(3, dtype=np.float32))
                state = Path(temp) / "state.json"
                safe_json_write(state, {"status": "ONE"})
                with self.assertRaises(FileExistsError):
                    safe_json_write(Path(temp) / "state.json", {"status": "TWO"})

    def test_gpu_preflight_allowlist_memory_and_zero_foreign_process(self):
        self.assertEqual(ALLOWED_PHYSICAL_GPUS, frozenset((0, 1, 2, 5)))
        self.assertEqual(EXCLUDED_PHYSICAL_GPUS, frozenset((3, 4, 6, 7)))
        gpu_rows = "0, GPU-0, 15\n1, GPU-1, 20\n2, GPU-2, 5\n5, GPU-5, 100"
        report = parse_gpu_snapshot(gpu_rows, "", requested_gpu=5)
        self.assertEqual(report.gpu_id, 5)
        self.assertEqual(report.foreign_compute_processes, 0)
        with self.assertRaises(R12ContractError):
            parse_gpu_snapshot(gpu_rows, "", requested_gpu=4)
        with self.assertRaises(R12ContractError):
            parse_gpu_snapshot(gpu_rows, "GPU-5, 321, 10", requested_gpu=5)
        with self.assertRaises(R12ContractError):
            parse_gpu_snapshot("5, GPU-5, 2000", "", requested_gpu=5)

    def test_source_ast_has_no_executable_unsafe_deserializer(self):
        package = Path(__file__).resolve().parents[1] / "src" / "whatsllm" / "experiments" / "r12"
        forbidden = {"pickle", "joblib"}
        for source in package.glob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name.split(".")[0] in forbidden for alias in node.names), source.name)
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or "").split(".")[0], forbidden, source.name)
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name):
                        self.assertNotIn(node.func.id, forbidden, source.name)
                    elif isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                        self.assertNotIn(node.func.value.id, forbidden, source.name)


if __name__ == "__main__":
    unittest.main()
