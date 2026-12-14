import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import whatsllm.lockbox as lockbox_mod
from whatsllm.metrics import (
    evaluate_predictions,
    paired_prompt_cluster_bootstrap,
    validate_probability_matrix,
)
from whatsllm.schema import CANONICAL_LABELS, EvaluationContractError
from whatsllm.split import _canonical_assignments, _canonical_json_hash, write_split_artifacts


def make_truth(repeats=2):
    rows = []
    index = 0
    for label in CANONICAL_LABELS:
        for repeat in range(repeats):
            rows.append(
                {
                    "id": f"row-{index:04d}",
                    "prompt_id": f"prompt-{index:04d}",
                    "model": label,
                }
            )
            index += 1
    return pd.DataFrame(rows)


def make_official_train():
    prompt_ids = [f"prompt-{index:03d}" for index in range(150)]
    order = sorted(
        prompt_ids,
        key=lambda prompt: hashlib.sha256(
            f"NTL-R03-PROSPECTIVE-LOCKBOX-V1::{prompt}".encode("utf-8")
        ).hexdigest(),
    )
    shortened = order[30]
    rows = []
    for prompt_index, prompt_id in enumerate(prompt_ids):
        for label_index, label in enumerate(CANONICAL_LABELS):
            if prompt_id == shortened and label_index == 0:
                continue
            rows.append({
                "id": f"id-{prompt_index:03d}-{label_index:02d}",
                "prompt_id": prompt_id,
                "text": f"Synthetic official response prompt {prompt_index} label {label_index}.",
                "model": label,
            })
    return pd.DataFrame(rows, columns=["id", "prompt_id", "text", "model"])


def valid_provenance():
    return {
        "folds": {
            str(fold): {"fit_scope": "train_fold_only", "model_id": f"fold-{fold}-model"}
            for fold in range(5)
        }
    }


class ProbabilityValidationTests(unittest.TestCase):
    def test_probability_matrix_aligns_by_id_not_row_order(self):
        expected_ids = ["a", "b", "c"]
        row_ids = ["c", "a", "b"]
        matrix = np.eye(3, len(CANONICAL_LABELS))
        aligned = validate_probability_matrix(
            matrix,
            row_ids,
            expected_ids,
            CANONICAL_LABELS,
        )
        self.assertTrue(np.array_equal(aligned, matrix[[1, 2, 0]]))

    def test_invalid_probability_contracts_rejected(self):
        ids = ["a", "b"]
        valid = np.full((2, len(CANONICAL_LABELS)), 1.0 / len(CANONICAL_LABELS))
        cases = [
            (valid.reshape(-1), CANONICAL_LABELS, ids),
            (valid[:, :17], CANONICAL_LABELS, ids),
            (np.where(np.indices(valid.shape)[1] == 0, np.nan, valid), CANONICAL_LABELS, ids),
            (np.where(np.indices(valid.shape)[1] == 0, np.inf, valid), CANONICAL_LABELS, ids),
            (np.where(np.indices(valid.shape)[1] == 0, -0.1, valid), CANONICAL_LABELS, ids),
            (valid * 0.8, CANONICAL_LABELS, ids),
            (np.eye(2, len(CANONICAL_LABELS)) * 0 + np.eye(2, len(CANONICAL_LABELS)) * 1.000005, CANONICAL_LABELS, ids),
            (valid, tuple(reversed(CANONICAL_LABELS)), ids),
            (valid, CANONICAL_LABELS, ["a", "a"]),
            (valid, CANONICAL_LABELS, ["a", "missing"]),
        ]
        for probs, labels, expected_ids in cases:
            with self.subTest(shape=np.asarray(probs).shape, labels=labels[:1]):
                with self.assertRaises(EvaluationContractError):
                    validate_probability_matrix(probs, ids, expected_ids, labels)


class EvaluationTests(unittest.TestCase):
    def test_metrics_align_predictions_and_probabilities_by_id(self):
        truth = make_truth(repeats=2)
        preds = truth[["id", "model"]].iloc[::-1].reset_index(drop=True)
        label_columns = list(CANONICAL_LABELS)
        probs = pd.DataFrame(
            np.full((len(truth), len(CANONICAL_LABELS)), 1.0 / len(CANONICAL_LABELS)),
            columns=label_columns,
        )
        probs.insert(0, "id", truth["id"])
        probs = probs.iloc[::-1].reset_index(drop=True)
        metrics = evaluate_predictions(truth, preds, probs)
        self.assertEqual(metrics["balanced_accuracy_18"], 1.0)
        self.assertEqual(metrics["ba_status"], "AVAILABLE_18_CLASSES")
        self.assertAlmostEqual(metrics["multi_class_log_loss"], np.log(18), places=8)
        self.assertEqual(len(metrics["per_class_recall"]), 18)
        self.assertEqual(np.asarray(metrics["confusion_matrix_18"]).shape, (18, 18))
        self.assertIn("anthropic", metrics["within_family_balanced_accuracy"])

    def test_nonuniform_probability_log_loss_aligns_by_shuffled_id(self):
        truth = make_truth(repeats=1)
        matrix = np.full((len(truth), len(CANONICAL_LABELS)), 0.1 / 17.0)
        for row_index, label in enumerate(truth["model"]):
            matrix[row_index, CANONICAL_LABELS.index(label)] = 0.9
        probs = pd.DataFrame(matrix, columns=list(CANONICAL_LABELS))
        probs.insert(0, "id", truth["id"])
        shuffled = probs.sample(frac=1.0, random_state=71).reset_index(drop=True)
        metrics = evaluate_predictions(truth, truth[["id", "model"]], shuffled)
        self.assertAlmostEqual(metrics["multi_class_log_loss"], -np.log(0.9), places=9)

    def test_missing_class_is_explicit_or_rejected(self):
        truth = make_truth(repeats=1).iloc[:-1].copy()
        pred = truth[["id", "model"]].copy()
        with self.assertRaises(EvaluationContractError):
            evaluate_predictions(truth, pred)
        metrics = evaluate_predictions(truth, pred, allow_incomplete_classes=True)
        self.assertIsNone(metrics["balanced_accuracy_18"])
        self.assertEqual(metrics["ba_status"], "UNAVAILABLE_MISSING_CLASSES")
        self.assertEqual(metrics["missing_classes"], [CANONICAL_LABELS[-1]])
        self.assertIsNotNone(metrics["supported_class_mean_recall"])

    def test_duplicate_or_mismatched_ids_rejected(self):
        truth = make_truth(repeats=1)
        duplicate_pred = truth[["id", "model"]].copy()
        duplicate_pred.loc[1, "id"] = duplicate_pred.loc[0, "id"]
        with self.assertRaises(EvaluationContractError):
            evaluate_predictions(truth, duplicate_pred)
        extra_pred = truth[["id", "model"]].copy()
        extra_pred.loc[0, "id"] = "extra"
        with self.assertRaises(EvaluationContractError):
            evaluate_predictions(truth, extra_pred)

    def test_paired_prompt_cluster_bootstrap_is_deterministic_and_explicit(self):
        rows = []
        for index in range(180):
            rows.append(
                {
                    "id": f"row-{index:04d}",
                    "prompt_id": f"prompt-{index:04d}",
                    "model": CANONICAL_LABELS[index % len(CANONICAL_LABELS)],
                }
            )
        truth = pd.DataFrame(rows)
        pred_a = truth[["id", "model"]].copy()
        pred_b = truth[["id", "model"]].copy()
        pred_b["model"] = pred_b["model"].map(
            lambda label: CANONICAL_LABELS[(CANONICAL_LABELS.index(label) + 1) % 18]
        )
        first = paired_prompt_cluster_bootstrap(
            truth, pred_a, pred_b, n_resamples=100, seed=7
        )
        second = paired_prompt_cluster_bootstrap(
            truth, pred_a, pred_b, n_resamples=100, seed=7
        )
        self.assertEqual(first, second)
        self.assertEqual(first["n_resamples"], 100)
        self.assertEqual(
            first["n_scoreable_draws"] + first["n_unscoreable_missing_class_draws"],
            100,
        )
        self.assertGreater(first["scoreable_draw_rate"], 0.9)
        self.assertLess(first["delta_b_minus_a"]["mean"], 0)
        self.assertIsNone(first["small_sample_warning"])

    def test_bootstrap_resamples_multirow_prompt_clusters(self):
        rows = []
        for prompt_index in range(12):
            for label_index, label in enumerate(CANONICAL_LABELS):
                for replicate in range(2):
                    rows.append({
                        "id": f"id-{prompt_index}-{label_index}-{replicate}",
                        "prompt_id": f"prompt-{prompt_index}",
                        "model": label,
                    })
        truth = pd.DataFrame(rows)
        pred_a = truth[["id", "model"]].copy()
        pred_b = truth[["id", "model"]].copy()
        pred_b.loc[pred_b.index[::7], "model"] = CANONICAL_LABELS[0]
        summary = paired_prompt_cluster_bootstrap(
            truth, pred_a, pred_b, n_resamples=50, seed=20261207
        )
        self.assertEqual(summary["n_prompt_clusters"], 12)
        self.assertIsNotNone(summary["small_sample_warning"])
        self.assertEqual(
            summary["n_scoreable_draws"] + summary["n_unscoreable_missing_class_draws"],
            50,
        )


class OOFContractTests(unittest.TestCase):
    def test_oof_requires_provenance_integral_folds_and_authoritative_truth(self):
        from whatsllm.metrics import validate_oof_contract
        from whatsllm.csv_utils import read_strict_csv

        with tempfile.TemporaryDirectory(prefix="ntl-r03-oof-") as temporary:
            root = Path(temporary)
            train_path = root / "train.csv"
            train = make_official_train()
            train.to_csv(train_path, index=False, lineterminator="\n")
            artifact_dir = root / "artifacts"
            manifest = write_split_artifacts(train_path, artifact_dir=artifact_dir)
            split_path = artifact_dir / "split_assignments.csv"
            manifest_path = artifact_dir / "split_manifest.json"
            split = read_strict_csv(split_path, ("id", "prompt_id", "partition", "dev_fold"))
            dev = split.loc[split["partition"] == "dev"].copy()
            dev["dev_fold"] = dev["dev_fold"].astype(int)
            truth_map = train.set_index("id")["model"]
            oof = dev.copy()
            oof["model"] = oof["id"].map(truth_map)
            for label in CANONICAL_LABELS:
                oof[f"prob_{label}"] = 1.0 / 18.0
            oof = oof[["id", "prompt_id", "dev_fold", "model"] + [f"prob_{label}" for label in CANONICAL_LABELS]]
            kwargs = {"_train_csv": train_path, "split_manifest_path": manifest_path, "access_log_path": root / "access.jsonl"}
            with (
                patch.object(lockbox_mod, "TRUSTED_OFFICIAL_TRAIN_SHA256", manifest["input_sha256"]),
                patch.object(lockbox_mod, "TRUSTED_CANONICAL_SPLIT_SHA256", manifest["canonical_split_sha256"]),
                patch.object(lockbox_mod, "TRUSTED_MANIFEST_CANONICAL_SHA256", manifest["manifest_canonical_sha256"]),
            ):
                self.assertTrue(validate_oof_contract(oof, str(split_path), valid_provenance(), **kwargs)["valid"])
                with self.assertRaises(EvaluationContractError):
                    validate_oof_contract(oof, str(split_path), None, **kwargs)
                bad_provenance = valid_provenance()
                bad_provenance["checkpoint_name"] = "generic-prefit-checkpoint"
                with self.assertRaises(EvaluationContractError):
                    validate_oof_contract(oof, str(split_path), bad_provenance, **kwargs)
                fractional = oof.copy()
                fractional["dev_fold"] = fractional["dev_fold"].astype(float)
                fractional.loc[fractional.index[0], "dev_fold"] = 1.5
                with self.assertRaises(EvaluationContractError):
                    validate_oof_contract(fractional, str(split_path), valid_provenance(), **kwargs)
                altered_truth = oof.copy()
                altered_truth.loc[altered_truth.index[0], "model"] = CANONICAL_LABELS[1]
                with self.assertRaises(EvaluationContractError):
                    validate_oof_contract(altered_truth, str(split_path), valid_provenance(), **kwargs)

                assignments = split.copy()
                assignments["dev_fold"] = assignments["dev_fold"].astype(int)
                lock_prompt = assignments.loc[assignments["partition"] == "prospective_lockbox", "prompt_id"].iloc[0]
                prompt_rows = train.groupby("prompt_id").size()
                dev_prompts = assignments.loc[(assignments["partition"] == "dev") & (assignments["dev_fold"] == 0), "prompt_id"].drop_duplicates()
                dev_prompt = next(prompt for prompt in dev_prompts if prompt_rows[prompt] == 18)
                assignments.loc[assignments["prompt_id"] == lock_prompt, ["partition", "dev_fold"]] = ["dev", 0]
                assignments.loc[assignments["prompt_id"] == dev_prompt, ["partition", "dev_fold"]] = ["prospective_lockbox", -1]
                assignments = assignments.sort_values("id", kind="mergesort").reset_index(drop=True)
                assignments.to_csv(split_path, index=False, lineterminator="\n")
                changed_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                changed_manifest.pop("manifest_canonical_sha256")
                changed_manifest["canonical_split_sha256"] = _canonical_json_hash(_canonical_assignments(assignments))
                changed_manifest["manifest_canonical_sha256"] = _canonical_json_hash(changed_manifest)
                manifest_path.write_text(json.dumps(changed_manifest, sort_keys=True) + "\n", encoding="utf-8")
                with self.assertRaises(EvaluationContractError):
                    validate_oof_contract(oof, str(split_path), valid_provenance(), **kwargs)


if __name__ == "__main__":
    unittest.main()
