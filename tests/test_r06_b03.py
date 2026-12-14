from __future__ import annotations

import csv
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from whatsllm.experiments.r06 import admission
from whatsllm.experiments.r06 import run_b03_r06 as r06_b03
from whatsllm.schema import CANONICAL_LABELS


ROOT = Path(__file__).resolve().parents[1]


def _dev_ids_from_label_free_split() -> set[str]:
    split_path = ROOT / "research/NTL-R06/artifacts/r06_split_assignments.csv"
    ids: set[str] = set()
    with split_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != (
            "id",
            "prompt_id",
            "partition",
            "r06_dev_fold",
            "r03_partition",
        ):
            raise AssertionError("R06 split header differs from its frozen label-free contract")
        for row in reader:
            if row["partition"] == "dev_50":
                ids.add(row["id"])
    return ids


class R06B03Tests(unittest.TestCase):
    def test_effective_class_mass_ratio_and_equal_mass_with_p2_incompleteness(self) -> None:
        p1 = admission.require_r06_admitted(
            admission.P1_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY"
        )
        p1p2 = admission.require_r06_admitted(
            admission.P1_P2_MANIFEST_PATH, allowed_scope="LOCAL_RESEARCH_ONLY"
        )
        p1_counter = Counter(p1["model"].to_pylist())
        combined_counter = Counter(p1p2["model"].to_pylist())
        p1_counts = {label: int(p1_counter.get(label, 0)) for label in CANONICAL_LABELS}
        combined_counts = {
            label: int(combined_counter.get(label, 0))
            for label in CANONICAL_LABELS
        }
        p2_counts = {label: combined_counts[label] - p1_counts[label] for label in CANONICAL_LABELS}
        self.assertEqual(sum(count > 0 for count in p2_counts.values()), 13)
        self.assertEqual(sum(p2_counts[label] for label in CANONICAL_LABELS if label.startswith("gpt-")), 0)

        official_labels = np.asarray([label for label in CANONICAL_LABELS for _ in range(40)], dtype=object)
        external_labels = np.asarray(p1p2["model"].to_pylist(), dtype=object)
        labels = np.concatenate([official_labels, external_labels])
        is_external = np.concatenate(
            [np.zeros(len(official_labels), dtype=bool), np.ones(len(external_labels), dtype=bool)]
        )

        for ratio in (2.0, 1.0):
            weights = r06_b03.compute_r06_class_mass_weights(
                labels,
                is_external,
                official_to_external_mass_ratio=ratio,
            )
            target = len(labels) / len(CANONICAL_LABELS)
            total_masses = []
            for label in CANONICAL_LABELS:
                class_mask = labels == label
                official_mass = float(weights[class_mask & ~is_external].sum(dtype=np.float64))
                external_mass = float(weights[class_mask & is_external].sum(dtype=np.float64))
                total_masses.append(official_mass + external_mass)
                self.assertAlmostEqual(official_mass / external_mass, ratio, delta=1e-12)
            self.assertLess(max(abs(value - target) for value in total_masses), 1e-12)

        official_only_weights = r06_b03.compute_r06_class_mass_weights(
            official_labels,
            np.zeros(len(official_labels), dtype=bool),
            official_to_external_mass_ratio=2.0,
        )
        official_masses = [
            float(official_only_weights[official_labels == label].sum(dtype=np.float64))
            for label in CANONICAL_LABELS
        ]
        self.assertLess(max(official_masses) - min(official_masses), 1e-12)

    def test_oof_scope_ids_metadata_and_no_pickle_artifacts(self) -> None:
        allowed_ids = _dev_ids_from_label_free_split()
        self.assertEqual(len(allowed_ids), 900)
        _dev, split_manifest = r06_b03.authenticate_r06_projection()
        split_sha = split_manifest["r06_split_sha256"]
        for experiment in r06_b03.EXPERIMENTS:
            run_dir = r06_b03.RUNS_ROOT / experiment.experiment_id
            oof_path = run_dir / "oof.parquet"
            table = pq.read_table(oof_path, columns=["id", "prompt_id", "dev_fold", "model"])
            self.assertEqual(table.num_rows, 900)
            oof_ids = set(table["id"].to_pylist())
            self.assertEqual(oof_ids, allowed_ids)
            metadata = pq.read_schema(oof_path).metadata or {}
            self.assertEqual(metadata[b"training_scope"], b"LOCAL_RESEARCH_ONLY")
            self.assertEqual(metadata[b"competition_submission_scope_status"], b"NOT_SUBMISSION_CLEARED")
            self.assertEqual(metadata[b"r06_split_sha256"].decode("ascii"), split_sha)
            for fold in range(5):
                fold_dir = run_dir / f"fold_{fold}"
                state = json.loads((fold_dir / "model_state.json").read_text(encoding="utf-8"))
                self.assertEqual(state["training_scope"], "LOCAL_RESEARCH_ONLY")
                self.assertEqual(state["competition_submission_scope_status"], "NOT_SUBMISSION_CLEARED")
                self.assertEqual(state["r06_split_sha256"], split_sha)
                manifest = json.loads((fold_dir / "artifact_manifest.json").read_text(encoding="utf-8"))
                self.assertIn("model_state.json", manifest["files"])
                self.assertIn("model_arrays.npz", manifest["files"])
                self.assertIn("fold_report.json", manifest["files"])
            forbidden_suffixes = {".pkl", ".pickle", ".joblib"}
            offenders = [
                path.relative_to(run_dir).as_posix()
                for path in run_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in forbidden_suffixes
            ]
            self.assertEqual(offenders, [])
        self.assertFalse((ROOT / "data/processed/lockbox_access_log.jsonl").exists())

    def test_reloaded_cold_start_single_batch_and_oof_parity(self) -> None:
        dev, manifest = r06_b03.authenticate_r06_projection()
        report = r06_b03.verify_cold_start_parity(
            dev,
            split_sha=manifest["r06_split_sha256"],
            save_reports=False,
        )
        self.assertEqual(report["fold_artifacts_checked"], 20)
        self.assertTrue(report["all_1v4_exact_zero"])
        self.assertEqual(report["max_1v4_difference"], 0.0)
        self.assertLess(report["max_vs_oof_difference"], 1e-12)


if __name__ == "__main__":
    unittest.main()
