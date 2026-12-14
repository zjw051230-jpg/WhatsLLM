"""Synthetic and contract tests for NTL-R10 Track S."""

from __future__ import annotations

import ast
import hashlib
import pathlib
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r10 import contracts
from whatsllm.experiments.r10 import track_s_domain as track_s


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _z(rows: int, seed: int = 19) -> np.ndarray:
    generator = np.random.Generator(np.random.PCG64(seed))
    return generator.normal(size=(rows, track_s.Z_WIDTH))


def _affine_model(
    model_id: str = "R10-S01",
    *,
    seed: int = 7,
    private: bool = True,
) -> track_s.TrackSModel:
    generator = np.random.Generator(np.random.PCG64(seed))
    shared = generator.normal(scale=0.03, size=(18, 297))
    official = generator.normal(scale=0.02, size=(18, 297)) if private else np.zeros_like(shared)
    external = generator.normal(scale=0.02, size=(18, 297)) if private else np.zeros_like(shared)
    return track_s.TrackSModel(
        model_id=model_id,
        shared_affine=shared,
        official_private_affine=official,
        external_private_affine=external,
        fit_ids=(),
        carrier_fit_ids=(),
        fit_code=0,
        seed=seed,
        steps=100,
        weighted_loss=0.0,
        branch_weight_mass={"official": 2 / 3, "external": 1 / 3},
    )


class TrackSParameterizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.labels = np.tile(np.asarray(contracts.CANONICAL_LABELS, dtype=object), 2)
        cls.sources = np.asarray(["official"] * 18 + ["p1"] * 9 + ["p2"] * 9, dtype=object)
        cls.ids = np.asarray([f"row-{index:03d}" for index in range(36)], dtype=object)
        cls.features = _z(36)

    def test_s01_and_capacity_control_have_exact_parameter_count(self) -> None:
        s01 = track_s.fit_track_s_arm(
            self.features,
            self.labels,
            self.sources,
            self.ids,
            "R10-S01",
            steps=1,
            carrier_fit_ids=self.ids[:27],
        )
        cap = track_s.fit_track_s_arm(
            self.features, self.labels, self.sources, self.ids, "R10-S00_cap", steps=1
        )
        self.assertEqual(track_s.parameter_count(s01), 16_038)
        self.assertEqual(track_s.parameter_count(cap), 16_038)
        self.assertEqual(s01.parameter_count, 16_038)
        self.assertEqual(cap.parameter_count, 16_038)
        self.assertAlmostEqual(s01.branch_weight_mass["official"], 2 / 3, places=12)
        self.assertAlmostEqual(s01.branch_weight_mass["external"], 1 / 3, places=12)
        self.assertEqual(set(s01.fit_ids), set(self.ids))
        self.assertFalse(set(self.ids[27:]).issubset(set(s01.carrier_fit_ids)))
        self.assertEqual(len(cap.fit_branch_sources), len(cap.fit_ids))
        with self.assertRaises(ValueError):
            track_s.predict_track_s_training(cap, self.features, self.sources)
        cap_train_probs = track_s.predict_track_s_training(
            cap, self.features, self.sources, ids=self.ids
        )
        branch_by_id = dict(zip(cap.fit_ids, cap.fit_branch_sources, strict=True))
        augmented = track_s.make_affine_features(self.features)
        expected_logits = augmented @ cap.shared_affine.T
        for index, row_id in enumerate(self.ids):
            branch = cap.official_private_affine if branch_by_id[row_id] == "official" else cap.external_private_affine
            expected_logits[index] += augmented[index] @ branch.T
        expected_logits -= expected_logits.max(axis=1, keepdims=True)
        expected_probs = np.exp(expected_logits)
        expected_probs /= expected_probs.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(cap_train_probs, expected_probs, atol=1e-12, rtol=0)

    def test_pooled_and_official_only_registered_heads_fit_the_expected_rows(self) -> None:
        pooled = track_s.fit_track_s_arm(
            self.features, self.labels, self.sources, self.ids, "R10-S00", steps=1
        )
        official = track_s.fit_track_s_arm(
            self.features, self.labels, self.sources, self.ids, "R10-S02", steps=1
        )
        self.assertEqual(pooled.parameter_count, 5_346)
        self.assertEqual(set(pooled.fit_ids), set(self.ids))
        self.assertEqual(official.parameter_count, 5_346)
        self.assertEqual(set(official.fit_ids), set(self.ids[:18]))
        self.assertFalse(set(self.ids[18:]).intersection(official.fit_ids))
        np.testing.assert_array_equal(official.official_private_affine, np.zeros((18, 297)))
        np.testing.assert_array_equal(official.external_private_affine, np.zeros((18, 297)))

    def test_zero_private_residual_is_exactly_the_pooled_head(self) -> None:
        s01 = _affine_model(private=False)
        s00 = track_s.TrackSModel(
            model_id="R10-S00",
            shared_affine=s01.shared_affine,
            official_private_affine=np.zeros_like(s01.shared_affine),
            external_private_affine=np.zeros_like(s01.shared_affine),
            fit_ids=(),
            carrier_fit_ids=(),
            fit_code=0,
            seed=7,
            steps=100,
            weighted_loss=0.0,
            branch_weight_mass={"official": 2 / 3, "external": 1 / 3},
        )
        features = _z(9, seed=4)
        np.testing.assert_array_equal(
            track_s.predict_track_s(s01, features), track_s.predict_track_s(s00, features)
        )

    def test_inference_always_uses_official_branch_and_ignores_source_column(self) -> None:
        model = _affine_model()
        features = _z(5, seed=11)
        expected = track_s.predict_track_s(model, features)
        external_tag = track_s.predict_track_s(
            model, features, source_indicator=["external"] * len(features)
        )
        shuffled_tags = track_s.predict_track_s(
            model, features, source_indicator=["external", "official", "p2", "p1", "unknown"]
        )
        np.testing.assert_array_equal(expected, external_tag)
        np.testing.assert_array_equal(expected, shuffled_tags)
        logits_official = track_s.make_affine_features(features) @ (
            model.shared_affine + model.official_private_affine
        ).T
        logits_external = track_s.make_affine_features(features) @ (
            model.shared_affine + model.external_private_affine
        ).T
        self.assertGreater(float(np.max(np.abs(logits_official - logits_external))), 1e-8)

    def test_single_shuffled_and_duplicated_rows_are_batch_invariant(self) -> None:
        model = _affine_model()
        features = _z(7, seed=42)
        batch = track_s.predict_track_s(model, features)
        permutation = np.asarray([5, 2, 6, 0, 4, 1, 3])
        shuffled = track_s.predict_track_s(model, features[permutation])
        np.testing.assert_allclose(shuffled, batch[permutation], atol=1e-6, rtol=0)
        duplicated = track_s.predict_track_s(model, np.concatenate([features, features[[2, 2]]]))
        np.testing.assert_allclose(duplicated[: len(features)], batch, atol=1e-6, rtol=0)
        np.testing.assert_allclose(duplicated[-2], batch[2], atol=1e-6, rtol=0)
        np.testing.assert_allclose(
            track_s.predict_track_s(model, features[[3]])[0], batch[3], atol=1e-6, rtol=0
        )


class TrackSDataBoundaryTests(unittest.TestCase):
    def test_s02_full_carrier_and_head_exclude_external_and_heldout_ids(self) -> None:
        dev_rows = []
        for class_index, label in enumerate(contracts.CANONICAL_LABELS):
            dev_rows.append(
                {
                    "id": f"official-held-{class_index:02d}",
                    "label": label,
                    "prompt_id": f"official-prompt-held-{class_index:02d}",
                    "prompt_key": f"official-key-held-{class_index:02d}",
                    "source_group": "official",
                    "fold": 0,
                }
            )
            dev_rows.append(
                {
                    "id": f"official-fit-{class_index:02d}",
                    "label": label,
                    "prompt_id": f"official-prompt-fit-{class_index:02d}",
                    "prompt_key": f"official-key-fit-{class_index:02d}",
                    "source_group": "official",
                    "fold": 1,
                }
            )
        dev = pd.DataFrame(dev_rows)
        p1 = pd.DataFrame(
            [{"id": f"p1-{i}", "label": label, "prompt_id": f"p1-prompt-{i}", "prompt_key": f"p1-key-{i}", "source_group": "p1"} for i, label in enumerate(contracts.CANONICAL_LABELS)]
        )
        p2 = pd.DataFrame(
            [{"id": f"p2-{i}", "label": label, "prompt_id": f"p2-prompt-{i}", "prompt_key": f"p2-key-{i}", "source_group": "p2"} for i, label in enumerate(contracts.CANONICAL_LABELS)]
        )
        reference_data = {"dev": dev, "p1": p1, "p2": p2}
        identity = pd.concat(
            [
                dev[["id", "source_group"]],
                p1[["id", "source_group"]],
                p2[["id", "source_group"]],
            ],
            ignore_index=True,
        )
        arrays = {"stub": _z(len(identity), seed=89).astype(np.float32)}
        cache = {"row_index_identity": identity, "arrays": arrays}
        expected_ids = tuple(sorted(dev.loc[dev["fold"].eq(1), "id"].astype(str)))
        digest = hashlib.sha256("\n".join(expected_ids).encode("utf-8")).hexdigest()

        class FakeCarrier:
            fit_id_sha256 = digest

            def transform(self, inputs: dict[str, np.ndarray]) -> np.ndarray:
                return _z(len(inputs["stub"]), seed=100)

        calls: list[dict[str, object]] = []

        def fake_fit_fold_safe_carrier(*args: object, **kwargs: object) -> tuple[FakeCarrier, str]:
            calls.append(dict(kwargs))
            return FakeCarrier(), "carrier-hash"

        with mock.patch.object(contracts, "fit_fold_safe_carrier", side_effect=fake_fit_fold_safe_carrier):
            model, carrier = track_s.fit_s02_full(
                cache, reference_data, heldout_fold=0, steps=1
            )
        self.assertEqual(calls[0]["official_only"], True)
        self.assertEqual(calls[0]["exclusion_folds"], (0,))
        self.assertIsInstance(carrier, FakeCarrier)
        self.assertEqual(set(model.fit_ids), set(expected_ids))
        self.assertEqual(set(model.carrier_fit_ids), set(expected_ids))
        forbidden = set(p1["id"]) | set(p2["id"]) | set(dev.loc[dev["fold"].eq(0), "id"])
        self.assertFalse(forbidden.intersection(model.fit_ids))
        self.assertFalse(forbidden.intersection(model.carrier_fit_ids))

    def test_fold_safe_outer_selection_excludes_heldout_official_rows(self) -> None:
        rows = []
        features = []
        for fold in range(5):
            for class_index, label in enumerate(contracts.CANONICAL_LABELS):
                rows.append(
                    {
                        "id": f"official-{fold}-{class_index}",
                        "label": label,
                        "source_group": "official",
                        "fold": fold,
                    }
                )
                features.append(_z(1, seed=fold * 100 + class_index)[0])
        for class_index, label in enumerate(contracts.CANONICAL_LABELS):
            rows.append(
                {"id": f"p1-{class_index}", "label": label, "source_group": "p1", "fold": -1}
            )
            features.append(_z(1, seed=900 + class_index)[0])
        frame = pd.DataFrame(rows)
        model = track_s.fit_outer_track_s_arm(
            np.asarray(features), frame, 2, "R10-S01", steps=1
        )
        self.assertFalse(any(row.startswith("official-2-") for row in model.fit_ids))
        self.assertEqual(sum(row.startswith("p1-") for row in model.fit_ids), 18)


class TrackSLengthAndOutputTests(unittest.TestCase):
    def test_outer_cutpoints_use_only_nonheldout_official_training_lengths(self) -> None:
        train_rows = pd.DataFrame(
            [
                {"source_group": "official", "fold": fold, "codepoint_length": fold * 10 + value}
                for fold in range(5)
                for value in range(8)
            ]
            + [{"source_group": "p1", "fold": -1, "codepoint_length": 1_000_000}]
        )
        heldout_rows = pd.DataFrame(
            [
                {"source_group": "official", "fold": 2, "codepoint_length": 100_000},
                {"source_group": "p2", "fold": -1, "codepoint_length": 2_000_000},
            ]
        )
        assignment = track_s.fit_outer_length_quartiles(train_rows, heldout_rows, 2)
        expected = track_s.fit_length_quartiles(
            train_rows.loc[
                train_rows["source_group"].eq("official") & train_rows["fold"].ne(2),
                "codepoint_length",
            ].tolist()
        )
        np.testing.assert_array_equal(np.asarray(assignment.cutpoints), expected)
        self.assertEqual(len(assignment.bins), 1)
        self.assertEqual(int(assignment.bins[0]), 4)

    def test_unicode_codepoint_quartiles_lower_ties_and_empty_bins(self) -> None:
        # Combining acute accent counts as a second code point; no text is emitted.
        training_text = ["a", "e\u0301", "猫", "🧪", "🧪🧪"]
        lengths = [len(value) for value in training_text]
        assignment = track_s.fit_assign_length_quartiles(
            lengths, [0, 0, 1, 2, 3, 4]
        )
        self.assertEqual(assignment.cutpoints, (1.0, 1.0, 2.0))
        np.testing.assert_array_equal(assignment.bins, np.asarray([1, 1, 1, 3, 4, 4], dtype=np.int8))

        probs = np.full((5, 18), 1 / 18, dtype=np.float64)
        probs[np.arange(5), np.arange(5)] = 1.0
        probs /= probs.sum(axis=1, keepdims=True)
        diagnostic = track_s.compute_length_slice_diagnostics(
            lengths,
            [0, 0, 1, 2, 3],
            [contracts.CANONICAL_LABELS[i] for i in range(5)],
            probs,
            [f"prompt-{i}" for i in range(5)],
            fold=3,
        )
        q2 = diagnostic.loc[diagnostic["slice"].eq("Q2")].iloc[0]
        self.assertTrue(bool(q2["empty_bin"]))
        self.assertEqual(q2["bin_status"], "empty")
        self.assertTrue(pd.isna(q2["hits"]))
        self.assertNotIn("text", {str(column).casefold() for column in diagnostic.columns})
        self.assertNotIn("passage", {str(column).casefold() for column in diagnostic.columns})
        self.assertEqual(set(diagnostic["scope_tag"]), {"LOCAL_RESEARCH_ONLY"})

    def test_source_diagnostics_are_train_only_and_prompt_weighted(self) -> None:
        labels = np.tile(np.asarray(contracts.CANONICAL_LABELS, dtype=object), 2)
        sources = np.asarray(["official"] * 18 + ["p1"] * 18)
        prompts = np.asarray([f"o-p{i // 2}" for i in range(18)] + [f"x-p{i // 2}" for i in range(18)])
        official_z = _z(18, seed=44)
        z = np.concatenate([official_z, official_z.copy()], axis=0)
        model = _affine_model(private=False)
        diagnostics = track_s.compute_source_diagnostics(z, labels, sources, prompts, model)
        self.assertEqual(len(diagnostics["source_class_support"]), 36)
        self.assertEqual(len(diagnostics["source_summary"]), 2)
        self.assertAlmostEqual(diagnostics["source_feature_distance"]["mean_euclidean_distance"], 0.0, places=12)
        self.assertAlmostEqual(
            diagnostics["source_class_support"].iloc[0]["effective_prompt_count"], 1.0, places=12
        )
        self.assertIn("train-only", diagnostics["interpretation"])

    def test_source_errors_use_training_routes_while_inference_stays_official(self) -> None:
        shared = np.zeros((18, 297), dtype=np.float64)
        official = np.zeros_like(shared)
        external = np.zeros_like(shared)
        official[0, -1] = 3.0
        external[1, -1] = 3.0
        model = track_s.TrackSModel(
            model_id="R10-S01",
            shared_affine=shared,
            official_private_affine=official,
            external_private_affine=external,
            fit_ids=("o", "e"),
            carrier_fit_ids=("o",),
            fit_code=0,
            seed=1,
            steps=100,
            weighted_loss=0.0,
            branch_weight_mass={"official": 0.5, "external": 0.5},
        )
        features = np.zeros((2, 296), dtype=np.float64)
        sources = ["official", "p2"]
        labels = [contracts.CANONICAL_LABELS[0], contracts.CANONICAL_LABELS[1]]
        routed = track_s.predict_track_s_training(model, features, sources)
        deployed = track_s.predict_track_s(model, features, source_indicator=sources)
        np.testing.assert_array_equal(np.argmax(routed, axis=1), [0, 1])
        np.testing.assert_array_equal(np.argmax(deployed, axis=1), [0, 0])
        diagnostics = track_s.compute_source_diagnostics(
            features, labels, sources, ["prompt-o", "prompt-e"], model
        )
        error_by_source = diagnostics["source_summary"].set_index("source")["train_error"]
        self.assertEqual(float(error_by_source["official"]), 0.0)
        self.assertEqual(float(error_by_source["external"]), 0.0)

    def test_s03_softens_only_q1_without_changing_argmax(self) -> None:
        probs = np.asarray([[0.70, 0.20, *([0.10 / 16] * 16)], [0.40, 0.35, *([0.25 / 16] * 16)]])
        softened = track_s.predict_s03(probs, [1, 2])
        self.assertEqual(int(np.argmax(softened[0])), int(np.argmax(probs[0])))
        self.assertEqual(int(np.argmax(softened[1])), int(np.argmax(probs[1])))
        np.testing.assert_array_equal(softened[1], probs[1])
        self.assertFalse(np.array_equal(softened[0], probs[0]))

    def test_canonical_oof_schema_has_both_probability_axes_and_scope(self) -> None:
        probabilities = np.full((2, 18), 1 / 18)
        frame = track_s.canonical_oof_frame(
            ["id-0", "id-1"], ["prompt-0", "prompt-1"], [0, 1], "R10-S01", probabilities
        )
        required = {
            "id",
            "prompt_id",
            "fold",
            "model",
            *track_s.PROBABILITY_COLUMNS,
            *track_s.LABEL_PROBABILITY_COLUMNS,
            "scope_tag",
            "submission_clearance",
        }
        self.assertEqual(set(frame.columns), required)
        self.assertEqual(set(frame["model"]), {"R10-S01"})
        self.assertEqual(set(frame["submission_clearance"]), {"NOT_SUBMISSION_CLEARED"})

    def test_five_fold_synthetic_smoke(self) -> None:
        rows: list[dict[str, object]] = []
        feature_rows: list[np.ndarray] = []
        for fold in range(5):
            for class_index, label in enumerate(contracts.CANONICAL_LABELS):
                rows.append(
                    {
                        "id": f"official-{fold}-{class_index:02d}",
                        "prompt_id": f"prompt-{fold}-{class_index:02d}",
                        "label": label,
                        "source_group": "official",
                        "fold": fold,
                    }
                )
                feature_rows.append(_z(1, seed=1000 + fold * 100 + class_index)[0])
        for class_index, label in enumerate(contracts.CANONICAL_LABELS):
            rows.append(
                {
                    "id": f"p1-{class_index:02d}",
                    "prompt_id": f"p1-prompt-{class_index:02d}",
                    "label": label,
                    "source_group": "p1",
                    "fold": -1,
                }
            )
            feature_rows.append(_z(1, seed=2000 + class_index)[0])
        frame = pd.DataFrame(rows)
        features = np.asarray(feature_rows)
        by_fold: list[np.ndarray] = []
        for fold in range(5):
            model = track_s.fit_outer_track_s_arm(
                features, frame, fold, "R10-S01", seed=20261207, steps=2
            )
            heldout = frame[frame["source_group"].eq("official") & frame["fold"].eq(fold)]
            heldout_positions = frame.index.get_indexer(heldout.index)
            probs = track_s.predict_track_s(model, features[heldout_positions])
            self.assertEqual(probs.shape, (18, 18))
            self.assertTrue(np.isfinite(probs).all())
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12, rtol=0)
            by_fold.append(probs)
        oof_probs = np.concatenate(by_fold, axis=0)
        self.assertEqual(oof_probs.shape, (90, 18))


class TrackSAstSafetyTests(unittest.TestCase):
    def test_module_ast_has_no_forbidden_serializers_or_deletion_calls(self) -> None:
        path = PROJECT_ROOT / "src" / "whatsllm" / "experiments" / "r10" / "track_s_domain.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        forbidden_modules = {"pickle", "joblib"}
        forbidden_calls = {"unlink", "remove", "rmtree"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertFalse(forbidden_modules.intersection(alias.name.split(".")[0] for alias in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or "").split(".")[0], forbidden_modules)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, forbidden_calls)
                elif isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, forbidden_calls)


if __name__ == "__main__":
    unittest.main()
