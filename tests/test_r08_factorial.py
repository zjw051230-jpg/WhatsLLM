from __future__ import annotations

import pathlib
import tempfile
import time
import unittest

import numpy as np
import pandas as pd
import torch
from unittest import mock

from whatsllm.experiments.r07.common import LABELS, LABEL_TO_IDX, compute_d2_class_weights
from whatsllm.experiments.r07.prompt_deconfound import fit_prompt_nuisance_whitener
from whatsllm.experiments.r07.track_a2_neural_deconfounded import fit_fold_fused_embeddings
from whatsllm.experiments.r08.contracts import BACKBONE_ORDER
from whatsllm.experiments.r08 import contracts
from whatsllm.experiments.r08.factorial import (
    CELL_SPECS,
    F0_SEEDS,
    R08ReadoutMLP,
    compute_d2_sample_weights,
    compute_r07_supcon_loss,
    evaluate_fresh_row04_parity,
    fit_r07_fused_representation,
    predict_logits,
    predict_single_passage,
    readout_parameter_counts,
    run_f0_factorial,
    train_readout_fold,
    transform_single_r07_representation,
    verify_archived_r07_replay,
)


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _manual_r07_supcon(
    projection: torch.Tensor,
    labels: torch.Tensor,
    weights: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    batch = projection.size(0)
    similarity = torch.matmul(projection, projection.T) / temperature
    eye = torch.eye(batch, dtype=torch.bool, device=projection.device)
    similarity = similarity.masked_fill(eye, -1e9)
    positive = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~eye)
    negative_weight = (~eye).float()
    maximum = similarity.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarity - maximum) * negative_weight
    denominator = torch.log(exp_similarity.sum(dim=1, keepdim=True).clamp(min=1e-12)) + maximum
    log_probability = similarity - denominator
    positive_counts = positive.float().sum(dim=1)
    valid = positive_counts > 0
    if valid.any():
        per_anchor = -(log_probability * positive.float()).sum(dim=1)[valid] / positive_counts[valid]
        return (per_anchor * weights[valid]).mean()
    return torch.tensor(0.0, device=projection.device)


def _make_preprocessing_fixture():
    rng = np.random.default_rng(31)
    rows = []
    for prompt_number, source in enumerate(["official"] * 4 + ["p1"] * 2):
        for class_index, label in enumerate(LABELS):
            rows.append(
                {
                    "id": f"fit-{prompt_number:02d}-{class_index:02d}",
                    "prompt_id": f"p-{prompt_number:02d}",
                    "prompt_key": f"{source}::p-{prompt_number:02d}",
                    "model": label,
                    "source_group": source,
                }
            )
    for class_index, label in enumerate(LABELS[:8]):
        rows.append(
            {
                "id": f"fit-p2-{class_index:02d}",
                "prompt_id": "p2-0",
                "prompt_key": "p2::p2-0",
                "model": label,
                "source_group": "p2",
            }
        )
    df_fit = pd.DataFrame(rows)
    n_fit = len(df_fit)
    matrices = {
        backbone: rng.normal(size=(n_fit + 4, 11)).astype(np.float32)
        for backbone in BACKBONE_ORDER
    }
    return df_fit, matrices, np.arange(n_fit), np.arange(n_fit, n_fit + 4)


def _make_f0_fixture():
    rng = np.random.default_rng(505)
    dev_rows = []
    for prompt_number in range(20):
        fold = prompt_number % 5
        for class_index, label in enumerate(LABELS):
            dev_rows.append(
                {
                    "id": f"dev-{prompt_number:02d}-{class_index:02d}",
                    "prompt_id": f"prompt-{prompt_number:02d}",
                    "prompt_key": f"dev::prompt-{prompt_number:02d}",
                    "model": label,
                    "source_group": "official",
                    "r06_dev_fold": fold,
                }
            )
    dev = pd.DataFrame(dev_rows)
    row_index = dev[["id"]].copy()
    mats = {
        backbone: rng.normal(size=(len(dev), 256)).astype(np.float32)
        for backbone in BACKBONE_ORDER
    }
    empty = pd.DataFrame(columns=["id", "prompt_id", "prompt_key", "model", "source_group"])
    return dev, empty.copy(), empty.copy(), row_index, mats


class R08FactorialTests(unittest.TestCase):
    def test_archived_manifest_prevalidation_precedes_any_oof_open_or_hash(self):
        with tempfile.TemporaryDirectory(prefix="r08-archive-audit-") as temp_dir:
            root = pathlib.Path(temp_dir)
            panel_path = root / "research/NTL-R07/panel_eval_final/artifact_manifest.json"
            baseline_path = root / "research/NTL-R06A/artifacts/unified_blend_summary.json"
            first_oof = root / "synthetic_archive/first/oof.parquet"
            panel_path.parent.mkdir(parents=True)
            baseline_path.parent.mkdir(parents=True)
            first_oof.parent.mkdir(parents=True)
            panel_path.write_text("{}", encoding="utf-8")
            baseline_path.write_text("{}", encoding="utf-8")
            first_oof.write_bytes(b"synthetic placeholder; must not be opened")

            panel = {
                "files": [],
                "input_sha256": {
                    "baseline": {"7g_source_manifest": "a" * 64},
                    "candidates": {"C2": "c" * 64, "A2_ctrl_random_neg_supcon": "d" * 64},
                },
            }
            groups = {"g1": ["first", "bad-later"]}
            sources = {
                "first": {
                    "relative_path": str(first_oof),
                    "file_sha256": "1" * 64,
                },
                "bad-later": {
                    "relative_path": "not-registered/bad.parquet",
                    "file_sha256": "2" * 64,
                },
            }
            for group_number in range(2, 8):
                source_name = f"source-{group_number}"
                groups[f"g{group_number}"] = [source_name]
                sources[source_name] = {
                    "relative_path": str(first_oof),
                    "file_sha256": f"{group_number}" * 64,
                }
            baseline = {"groups": groups, "oof_sources": sources}

            def fake_manifest_loader(path, *args, **kwargs):
                path = pathlib.Path(path)
                if path == panel_path:
                    return panel
                if path == baseline_path:
                    return baseline
                raise AssertionError(f"unexpected manifest load: {path}")

            opened_oofs: list[pathlib.Path] = []
            hashed_oofs: list[pathlib.Path] = []
            original_open = contracts.open_validated_regular_binary
            original_sha = contracts.sha256_file

            def open_spy(path, *args, **kwargs):
                path = pathlib.Path(path)
                if path.suffix == ".parquet":
                    opened_oofs.append(path)
                return original_open(path, *args, **kwargs)

            def sha_spy(path, *args, **kwargs):
                path = pathlib.Path(path)
                if path.suffix == ".parquet":
                    hashed_oofs.append(path)
                return original_sha(path, *args, **kwargs)

            with (
                mock.patch.object(contracts, "verify_split_and_admission", return_value={"dev": pd.DataFrame({"id": ["x"], "prompt_id": ["p"], "model": [LABELS[0]]})}),
                mock.patch.object(contracts, "load_validated_json", side_effect=fake_manifest_loader),
                mock.patch.object(contracts, "open_validated_regular_binary", side_effect=open_spy),
                mock.patch.object(contracts, "sha256_file", side_effect=sha_spy),
            ):
                with self.assertRaisesRegex(ValueError, "outside allowlisted root"):
                    verify_archived_r07_replay(
                        root,
                        baseline_summary_path=baseline_path,
                        panel_manifest_path=panel_path,
                        c2_oof_path="synthetic_archive/C2/oof.parquet",
                        a2_oof_path="synthetic_archive/A2/oof.parquet",
                        extra_allowed_roots=[root / "synthetic_archive"],
                    )
            self.assertEqual(opened_oofs, [])
            self.assertEqual(hashed_oofs, [])

    def test_readout_architecture_supcon_parity_and_ce_only_gradient_boundary(self):
        model = R08ReadoutMLP()
        self.assertEqual(readout_parameter_counts(model), {"total": 623826, "logit_path": 549906, "supcon_head": 73920})

        torch.manual_seed(47)
        projection = torch.nn.functional.normalize(torch.randn(40, 192), dim=-1)
        labels = torch.as_tensor(np.arange(40) % 18, dtype=torch.long)
        weights = torch.linspace(0.5, 1.5, 40)
        actual = compute_r07_supcon_loss(projection, labels, weights, temperature=0.12)
        expected = _manual_r07_supcon(projection, labels, weights, temperature=0.12)
        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

        X = np.random.default_rng(48).normal(size=(36, 1024)).astype(np.float32)
        y = np.arange(36, dtype=np.int64) % 18
        sample_weight = np.linspace(0.7, 1.3, 36)
        head_seed = 20261219
        torch.manual_seed(head_seed)
        before = R08ReadoutMLP()
        projection_before = {name: value.detach().clone() for name, value in before.proj.state_dict().items()}
        trained, trace = train_readout_fold(
            X,
            y,
            sample_weight,
            objective="ce_only",
            head_seed=head_seed,
            epochs=1,
            device="cpu",
        )
        self.assertEqual(trace["head_seed"], head_seed)
        self.assertEqual(trace["permutation_seed"], head_seed)
        for name, value in trained.proj.state_dict().items():
            torch.testing.assert_close(value, projection_before[name], rtol=0.0, atol=0.0)
        for parameter in trained.proj.parameters():
            self.assertTrue(parameter.grad is None or torch.count_nonzero(parameter.grad).item() == 0)

    def test_r07_preprocessing_whitener_d2_and_single_vector_parity(self):
        df_fit, mats, fit_rows, val_rows = _make_preprocessing_fixture()
        seed, fold, pca_dim = 20261207, 3, 5
        expected_x_fit, expected_x_val, _ = fit_fold_fused_embeddings(
            mats,
            fit_rows,
            val_rows,
            pca_dim_per_backbone=pca_dim,
            seed=seed + fold,
        )
        actual_x_fit, actual_x_val, fit_state = fit_r07_fused_representation(
            mats,
            fit_rows,
            val_rows,
            df_fit,
            seed=seed,
            fold=fold,
            pca_dim_per_backbone=pca_dim,
        )
        np.testing.assert_array_equal(actual_x_fit, expected_x_fit)
        np.testing.assert_array_equal(actual_x_val, expected_x_val)

        y_idx = np.asarray([LABEL_TO_IDX[label] for label in df_fit["model"]], dtype=np.int64)
        reference_whitener = fit_prompt_nuisance_whitener(
            expected_x_fit,
            df_fit["prompt_key"].tolist(),
            y_idx,
            df_fit["source_group"].tolist(),
            num_classes=18,
            lambda_prompt=6.0,
            lambda_ridge=0.08,
            l2_normalize=True,
        )
        np.testing.assert_array_equal(fit_state.whitener.mean, reference_whitener.mean)
        np.testing.assert_array_equal(fit_state.whitener.transform_matrix, reference_whitener.transform_matrix)
        np.testing.assert_array_equal(fit_state.whitener.transform(actual_x_fit), reference_whitener.transform(expected_x_fit))
        np.testing.assert_array_equal(
            compute_d2_sample_weights(df_fit),
            compute_d2_class_weights(df_fit["model"].tolist(), df_fit["source_group"].tolist()),
        )
        single = {name: values[val_rows[0]] for name, values in mats.items()}
        transformed = transform_single_r07_representation(single, fit_state, mode="X")
        self.assertEqual(transformed.shape, (1, 4 * pca_dim))
        np.testing.assert_allclose(transformed[0], expected_x_val[0], rtol=0.0, atol=1e-14)
        transformed_z = transform_single_r07_representation(single, fit_state, mode="Z")
        np.testing.assert_allclose(transformed_z, reference_whitener.transform(expected_x_val[:1]), rtol=0.0, atol=1e-14)

    def test_unified_f0_runner_all_cells_both_seeds_and_safe_artifacts(self):
        dev, p1, p2, row_index, mats = _make_f0_fixture()
        allowed_root = ROOT / "runs" / "NTL-R08"
        allowed_root.mkdir(parents=True, exist_ok=True)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        started = time.perf_counter()
        try:
            with tempfile.TemporaryDirectory(prefix="r08-f0-unit-", dir=allowed_root) as temp_dir:
                result = run_f0_factorial(
                    dev,
                    p1,
                    p2,
                    row_index,
                    mats,
                    project_root=ROOT,
                    epochs=2,
                    pca_dim_per_backbone=256,
                    output_dir=pathlib.Path(temp_dir) / "artifacts",
                    device="cpu",
                )
                self.assertEqual(set(result["cells"]), set(CELL_SPECS))
                for cell_id in CELL_SPECS:
                    self.assertEqual(set(result["cells"][cell_id]["seed_results"]), set(F0_SEEDS))
                    for seed in F0_SEEDS:
                        seed_result = result["cells"][cell_id]["seed_results"][seed]
                        self.assertEqual(len(seed_result["oof"]), len(dev))
                        self.assertEqual(set(seed_result["oof"]["fold"]), {0, 1, 2, 3, 4})
                        self.assertTrue(all(f"prob_{i}" in seed_result["oof"] for i in range(18)))
                        self.assertTrue(all(f"logit_{i}" in seed_result["oof"] for i in range(18)))
                for seed in F0_SEEDS:
                    for fold in range(5):
                        traces = [
                            result["cells"][cell]["seed_results"][seed]["fits"][fold]
                            for cell in CELL_SPECS
                        ]
                        self.assertEqual({item["head_seed"] for item in traces}, {seed + 10 * fold})
                        self.assertEqual({item["permutation_seed"] for item in traces}, {seed + 10 * fold})
                        self.assertEqual(len({item["initial_state_sha256"] for item in traces}), 1)
                        self.assertEqual(len({item["batch_orders_sha256"] for item in traces}), 1)
                contrasts = result["contrasts_by_seed"]
                for seed in F0_SEEDS:
                    metrics = {
                        cell: result["cells"][cell]["seed_results"][seed]["metrics"]
                        for cell in CELL_SPECS
                    }
                    expected_did_ba = (
                        metrics["r08_04_f0_whitened_supcon"]["balanced_accuracy_18"]
                        - metrics["r08_03_f0_whitened_ce"]["balanced_accuracy_18"]
                    ) - (
                        metrics["r08_02_f0_raw_supcon"]["balanced_accuracy_18"]
                        - metrics["r08_01_f0_raw_ce"]["balanced_accuracy_18"]
                    )
                    self.assertAlmostEqual(
                        contrasts[seed]["difference_in_differences"]["balanced_accuracy_18"],
                        expected_did_ba,
                    )
                    expected_did_ll = (
                        metrics["r08_04_f0_whitened_supcon"]["multi_class_log_loss"]
                        - metrics["r08_03_f0_whitened_ce"]["multi_class_log_loss"]
                    ) - (
                        metrics["r08_02_f0_raw_supcon"]["multi_class_log_loss"]
                        - metrics["r08_01_f0_raw_ce"]["multi_class_log_loss"]
                    )
                    self.assertAlmostEqual(
                        contrasts[seed]["difference_in_differences"]["multi_class_log_loss"],
                        expected_did_ll,
                    )
                for metric in ("balanced_accuracy_18", "multi_class_log_loss"):
                    expected_mean = np.mean(
                        [contrasts[seed]["difference_in_differences"][metric] for seed in F0_SEEDS]
                    )
                    self.assertAlmostEqual(result["mean_contrast"]["difference_in_differences"][metric], expected_mean)
                saved_files = list(pathlib.Path(temp_dir).rglob("*"))
                self.assertTrue(any(path.suffix == ".parquet" for path in saved_files))
                self.assertTrue(any(path.suffix == ".npz" for path in saved_files))
                self.assertTrue(any(path.name == "fit_manifest.json" for path in saved_files))
                self.assertTrue(any(path.name == "contrast_summary.json" for path in saved_files))
                self.assertFalse(any(path.suffix.casefold() in {".pkl", ".pickle", ".joblib"} for path in saved_files))

            X = np.random.default_rng(901).normal(size=(32, 1024)).astype(np.float32)
            y = np.arange(32, dtype=np.int64) % 18
            inference_model, _ = train_readout_fold(
                X,
                y,
                np.ones(len(y)),
                objective="ce_only",
                head_seed=77,
                epochs=1,
                device="cpu",
            )
            batched = predict_logits(inference_model, X)
            individual = np.vstack([predict_single_passage(inference_model, row)[0] for row in X])
            self.assertLessEqual(float(np.max(np.abs(batched - individual))), 1e-6)
        finally:
            torch.set_num_threads(old_threads)
        self.assertGreater(time.perf_counter() - started, 0.0)

    def test_archived_replay_if_present_and_all_fresh_parity_statuses(self):
        try:
            replay = verify_archived_r07_replay(ROOT)
        except ValueError as exc:
            if "Artifact path does not exist" in str(exc):
                self.skipTest("archived OOF replay inputs are not complete in this workspace")
            raise
        self.assertEqual(replay["status"], "ARCHIVED_REPLAY_VERIFIED")
        self.assertEqual(replay["metrics"]["7g"]["exact_hits"], 371)
        self.assertEqual(replay["metrics"]["B8"]["exact_hits"], 384)
        self.assertEqual(replay["metrics"]["C9"]["exact_hits"], 406)
        self.assertAlmostEqual(replay["metrics"]["C9"]["balanced_accuracy_18"], 0.4511111111111112, delta=1e-12)
        self.assertAlmostEqual(replay["metrics"]["C9"]["multi_class_log_loss"], 1.6987145069241831, delta=1e-12)

        rng = np.random.default_rng(1212)
        labels = np.asarray(list(LABELS) * 2, dtype=object)
        ids = [f"synthetic-{index:03d}" for index in range(len(labels))]
        prompts = [f"p-{index // 18:02d}" for index in range(len(labels))]
        a2 = rng.uniform(0.01, 1.0, size=(len(labels), 18))
        a2 /= a2.sum(axis=1, keepdims=True)
        b8 = [rng.uniform(0.01, 1.0, size=(len(labels), 18)) for _ in range(8)]
        b8 = [item / item.sum(axis=1, keepdims=True) for item in b8]

        def table(probabilities: np.ndarray) -> pd.DataFrame:
            frame = pd.DataFrame({"id": ids, "prompt_id": prompts, "y_true": labels})
            for index in range(18):
                frame[f"prob_{index}"] = probabilities[:, index]
            return frame

        archived = table(a2)
        exact = evaluate_fresh_row04_parity(archived.copy(), archived, b8)
        self.assertEqual(exact["status"], "BITWISE_PARITY")

        tiny_change = a2.copy()
        tiny_change += rng.normal(0.0, 2e-9, size=tiny_change.shape)
        tiny_change = np.maximum(tiny_change, 1e-12)
        tiny_change /= tiny_change.sum(axis=1, keepdims=True)
        numerical = evaluate_fresh_row04_parity(table(tiny_change), archived, b8)
        self.assertEqual(numerical["status"], "NUMERICAL_PARITY_PASS")
        self.assertLessEqual(numerical["max_aligned_a2_probability_diff"], 5e-6)

        changed = a2.copy()
        changed[0] = np.roll(changed[0], 4)
        mismatch = evaluate_fresh_row04_parity(table(changed), archived, b8)
        self.assertEqual(mismatch["status"], "PARITY_MISMATCH_WITHHOLD_REPLICATION")


if __name__ == "__main__":
    unittest.main()
