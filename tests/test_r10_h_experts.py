from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from whatsllm.experiments.r10 import contracts
from whatsllm.experiments.r10 import track_h_experts as track_h


def _synthetic_split(seed: int, *, per_class: int = 2):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(18, dtype=np.int64), per_class)
    features = rng.normal(0.0, 0.15, size=(len(labels), 296))
    for index in range(18):
        features[labels == index, index] += 0.6
    sources = np.tile(np.asarray(["official", "p1"]), len(labels) // 2)
    return features, labels, sources


def _positive_probabilities(seed: int, rows: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    values = rng.uniform(0.05, 1.0, size=(rows, 18))
    return values / values.sum(axis=1, keepdims=True)


class TrackHExpertsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.z_train, cls.y_train, cls.sources = _synthetic_split(44)
        cls.z_val, cls.y_val, _ = _synthetic_split(45, per_class=1)
        cls.anchor = _positive_probabilities(46, len(cls.z_val))
        cls.ids = [f"dev-{index:03d}" for index in range(len(cls.z_val))]
        cls.fit_h02 = track_h.fit_h_arm(
            cls.z_train,
            cls.y_train,
            cls.sources,
            "R10-H02",
            exclusion_folds=(0,),
        )
        cls.fit_h03 = track_h.fit_h_arm(
            cls.z_train,
            cls.y_train,
            cls.sources,
            "R10-H03",
            exclusion_folds=(0,),
        )

    def test_exact_parameter_counts(self):
        self.assertEqual(track_h.parameter_counts("R10-H00"), {
            "total_trainable": 15453,
            "active_conditional": 15453,
        })
        self.assertEqual(track_h.parameter_counts("R10-H02"), {
            "total_trainable": 15453,
            "active_conditional": 14562,
        })
        self.assertEqual(track_h.parameter_counts("R10-H04"), {
            "total_trainable": 15453,
            "active_conditional": 14562,
        })
        self.assertEqual(track_h.parameter_counts("R10-H03")["total_trainable"], 15345)

    def test_alpha_endpoints_and_h03_two_taxonomy_conservation(self):
        anchor = self.anchor
        h02_prediction = track_h.predict_h_arm(
            self.fit_h02, self.z_val, anchor_probabilities=anchor, alpha=0.0
        )
        np.testing.assert_allclose(
            h02_prediction["conditional_probabilities"], anchor, atol=0.0, rtol=0.0
        )
        h02_alpha_one = track_h.predict_h_arm(
            self.fit_h02, self.z_val, anchor_probabilities=anchor, alpha=1.0
        )["conditional_probabilities"]
        np.testing.assert_allclose(
            contracts.aggregate_probabilities(h02_alpha_one, contracts.GROUP_INDICES),
            contracts.aggregate_probabilities(anchor, contracts.GROUP_INDICES),
            atol=1e-12,
            rtol=0.0,
        )

        h03_cond = track_h.predict_h_arm(
            self.fit_h03, self.z_val, anchor_probabilities=anchor, alpha=0.5
        )["conditional_probabilities"]
        np.testing.assert_allclose(
            contracts.aggregate_probabilities(h03_cond, contracts.FAMILY_INDICES),
            contracts.aggregate_probabilities(anchor, contracts.FAMILY_INDICES),
            atol=1e-12,
            rtol=0.0,
        )
        np.testing.assert_allclose(
            contracts.aggregate_probabilities(h03_cond, contracts.GROUP_INDICES),
            contracts.aggregate_probabilities(anchor, contracts.GROUP_INDICES),
            atol=1e-12,
            rtol=0.0,
        )
        self.assertTrue(np.all(h03_cond[:, 16] >= 0.0))
        self.assertTrue(np.all(h03_cond[:, 17] >= 0.0))

    def test_single_row_shuffled_duplicate_batch_inference(self):
        permutation = np.asarray([7, 1, 12, 1, 0, 7, 5], dtype=np.int64)
        batch = track_h.predict_h_arm(self.fit_h02, self.z_val[permutation])
        for output_index, source_index in enumerate(permutation):
            expected = track_h.predict_h_arm(self.fit_h02, self.z_val[source_index : source_index + 1])
            np.testing.assert_allclose(
                batch["probabilities"][output_index : output_index + 1],
                expected["probabilities"],
                atol=1e-6,
                rtol=0.0,
            )
            self.assertAlmostEqual(
                float(batch["router_probabilities"][output_index].sum()), 1.0, places=12
            )

    def test_validation_labels_do_not_change_fitted_weight_digest(self):
        reversed_ids = list(reversed(self.ids))
        reversed_anchor = self.anchor[::-1].copy()
        first = track_h.fit_predict_h02_split(
            self.z_train,
            self.z_val,
            self.y_train,
            self.sources,
            anchor_probabilities=reversed_anchor,
            anchor_ids=reversed_ids,
            train_ids=[f"train-{i}" for i in range(len(self.y_train))],
            val_ids=self.ids,
            y_val=self.y_val,
            exclusion_folds=(0,),
            carrier_sha256="a" * 64,
        )
        changed_labels = (self.y_val + 1) % 18
        second = track_h.fit_predict_h02_split(
            self.z_train,
            self.z_val,
            self.y_train,
            self.sources,
            anchor_probabilities=reversed_anchor,
            anchor_ids=reversed_ids,
            train_ids=[f"train-{i}" for i in range(len(self.y_train))],
            val_ids=self.ids,
            y_val=changed_labels,
            exclusion_folds=(0,),
            carrier_sha256="a" * 64,
        )
        self.assertEqual(first["fit_artifacts"]["producer"], "r10.track_h_experts.H02")
        self.assertEqual(first["fit_artifacts"]["sha256"], second["fit_artifacts"]["sha256"])
        self.assertEqual(len(first["fit_artifacts"]["sha256"]), 64)
        self.assertTrue(all(character in "0123456789abcdef" for character in first["fit_artifacts"]["sha256"]))
        self.assertEqual(first["metadata"]["anchor_alignment"], "canonical_id_reindex")
        self.assertEqual(first["metadata"]["anchor_model"], "r08_Row10_B8")
        json.dumps(first["metadata"], allow_nan=False)
        json.dumps(first["fit_artifacts"], allow_nan=False)
        np.testing.assert_allclose(first["probabilities"], second["probabilities"], atol=0.0, rtol=0.0)
        self.assertTrue(np.isfinite(first["logits"]).all())
        self.assertTrue(np.allclose(np.exp(first["logits"]).sum(axis=1), 1.0, atol=1e-12))

    def test_p2_missing_class_weights_and_normalization(self):
        labels = []
        sources = []
        for class_index, label in enumerate(contracts.CANONICAL_LABELS):
            labels.append(label)
            sources.append("official")
            if class_index < 15:
                labels.append(label)
                sources.append("p2")
        weights = track_h.compute_d2_weights(labels, sources)
        indices = np.asarray([contracts.LABEL_TO_INDEX[value] for value in labels])
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        for class_index in range(18):
            self.assertAlmostEqual(float(weights[indices == class_index].sum()), 1.0 / 18.0, places=12)
        for class_index in range(15):
            official = sum(
                weight
                for weight, index, source in zip(weights, indices, sources, strict=True)
                if index == class_index and source == "official"
            )
            external = sum(
                weight
                for weight, index, source in zip(weights, indices, sources, strict=True)
                if index == class_index and source == "p2"
            )
            self.assertAlmostEqual(official / external, 2.0, places=12)

    def test_diagnostics_report_both_oracle_denominators(self):
        labels = np.arange(18, dtype=np.int64)
        probabilities = np.full((18, 18), 1e-5, dtype=np.float64)
        probabilities[np.arange(18), labels] = 1.0
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        diagnostics = track_h.group_diagnostics(labels, probabilities)
        oracle = diagnostics["oracle_within_group_accuracy"]
        self.assertEqual(oracle["all_true_group_rows"]["numerator"], 18)
        self.assertEqual(oracle["all_true_group_rows"]["denominator"], 18)
        self.assertEqual(oracle["correctly_routed_rows"]["numerator"], 18)
        self.assertEqual(oracle["correctly_routed_rows"]["denominator"], 18)
        self.assertEqual(diagnostics["mapped_group_accuracy"], 1.0)
        self.assertEqual(diagnostics["sum_prob_group_accuracy"], 1.0)
        self.assertEqual(diagnostics["six_family_accuracy"], 1.0)

    def test_oof_schema_is_canonical_and_stamped(self):
        frame = track_h.make_h_oof_frame(
            ["row-a", "row-b"],
            ["prompt-a", "prompt-b"],
            2,
            "R10-H02_cond",
            self.anchor[:2],
        )
        required = {
            "id",
            "prompt_id",
            "fold",
            "model",
            "scope_tag",
            "submission_clearance",
            *(f"p_{index:02d}" for index in range(18)),
            *(f"prob_{label}" for label in contracts.CANONICAL_LABELS),
        }
        self.assertTrue(required.issubset(frame.columns))
        self.assertTrue(frame["scope_tag"].eq("LOCAL_RESEARCH_ONLY").all())
        self.assertTrue(frame["submission_clearance"].eq("NOT_SUBMISSION_CLEARED").all())
        np.testing.assert_allclose(frame[[f"p_{i:02d}" for i in range(18)]].to_numpy(), self.anchor[:2])
        self.assertEqual(len(frame), 2)

    def test_five_fold_synthetic_smoke_across_all_arms(self):
        for fold in range(5):
            z_train, y_train, sources = _synthetic_split(100 + fold, per_class=1)
            z_val, y_val, _ = _synthetic_split(200 + fold, per_class=1)
            anchor = _positive_probabilities(300 + fold, len(z_val))
            outputs = track_h.fit_predict_h_arms_split(
                z_train,
                z_val,
                y_train,
                sources,
                anchor_probabilities=anchor,
                anchor_ids=[f"v-{fold}-{i}" for i in range(len(z_val))],
                val_ids=[f"v-{fold}-{i}" for i in range(len(z_val))],
                y_val=y_val,
                exclusion_folds=(fold,),
            )
            self.assertEqual(set(outputs), set(track_h.ARM_IDS))
            for arm, output in outputs.items():
                self.assertEqual(output["probabilities"].shape, (18, 18))
                self.assertEqual(output["conditional_probabilities"].shape, (18, 18))
                self.assertTrue(np.isfinite(output["probabilities"]).all())
                self.assertTrue(np.allclose(output["probabilities"].sum(axis=1), 1.0, atol=1e-12))
                self.assertEqual(
                    output["metadata"]["training_steps_per_seed"], track_h.TRAIN_STEPS
                )
                self.assertEqual(output["metadata"]["scope_tag"], "LOCAL_RESEARCH_ONLY")
                self.assertEqual(output["metadata"]["submission_clearance"], "NOT_SUBMISSION_CLEARED")
                self.assertEqual(
                    output["fit_artifacts"]["parameter_counts"]["total_trainable"],
                    track_h.parameter_counts(arm)["total_trainable"],
                )
                self.assertEqual(output["parameter_counts"], track_h.parameter_counts(arm))
                self.assertEqual(
                    output["diagnostics"]["parameter_counts"],
                    track_h.parameter_counts(arm),
                )

    def test_h_joint_private_heads_are_distinct_from_flat_auxiliary(self):
        model = track_h._seed_for_model(
            "R10-H_joint", 20261207, track_h.MAIN_PARTITION
        )
        parameter_total = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(parameter_total, 16335)
        x = torch.as_tensor(self.z_train[:18], dtype=torch.float64)
        y = torch.as_tensor(self.y_train[:18], dtype=torch.long)
        _router, local_logits, _hidden, flat_before = model.forward_details(x)
        self.assertIsNotNone(flat_before)
        cond_loss = torch.zeros((), dtype=torch.float64)
        for part_index, (_name, indices) in enumerate(track_h.MAIN_PARTITION):
            mask = torch.isin(y, torch.as_tensor(indices, dtype=torch.long))
            local_map = {int(value): position for position, value in enumerate(indices)}
            local_target = torch.as_tensor(
                [local_map[int(value)] for value in y[mask]], dtype=torch.long
            )
            cond_loss = cond_loss + F.cross_entropy(
                local_logits[part_index][mask], local_target
            )
        flat_loss = F.cross_entropy(flat_before, y)
        private_u = model.experts[0].U
        private_grad = torch.autograd.grad(cond_loss, private_u, retain_graph=True)[0]
        flat_grad = torch.autograd.grad(flat_loss, private_u)[0]
        self.assertGreater(float(private_grad.norm()), 0.0)
        self.assertGreater(float(flat_grad.norm()), 0.0)
        old_local = local_logits[0].detach().clone()
        old_flat = flat_before.detach().clone()
        with torch.no_grad():
            model.experts[0].W.add_(0.1)
        _router, local_after, _hidden, flat_after = model.forward_details(x)
        self.assertGreater(float((old_local - local_after[0].detach()).abs().max()), 0.0)
        torch.testing.assert_close(old_flat, flat_after, atol=0.0, rtol=0.0)

    def test_fitted_weights_have_a_stable_real_digest(self):
        digest = self.fit_h02.fit_sha256
        self.assertEqual(len(digest), 64)
        repeated_digest, repeated_seed_digests = track_h._ensemble_digest(
            self.fit_h02.members, self.fit_h02.seeds
        )
        self.assertEqual(digest, repeated_digest)
        self.assertEqual(self.fit_h02.seed_sha256, repeated_seed_digests)
        self.assertEqual(self.fit_h02.fit_artifacts["weights_sha256"], digest)
        self.assertEqual(len(self.fit_h02.seed_sha256), 2)

    def test_ast_safety_has_no_dynamic_serialization_or_deletion_calls(self):
        source = Path(track_h.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden = {
            "pick" + "le",
            "job" + "lib",
            "un" + "link",
            "re" + "move",
            "rm" + "tree",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden)
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden)
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden)
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, forbidden)
                if isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, forbidden)
        self.assertNotIn("/" + "home/", source)
        self.assertNotIn("/" + "Users/", source)


if __name__ == "__main__":
    unittest.main()
