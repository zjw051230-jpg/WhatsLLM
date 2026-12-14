"""Unit tests for NTL-R10 Track F fusion and nested calibration."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import pathlib
import unittest
from unittest import mock

import numpy as np
from scipy.special import logsumexp

from whatsllm.experiments.r10 import contracts
from whatsllm.experiments.r10 import track_f_fusion as track_f


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _softmax(logits: np.ndarray) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64)
    return np.exp(values - logsumexp(values, axis=1, keepdims=True))


def _synthetic_replay(seed: int = 20261207) -> dict[str, object]:
    rng = np.random.Generator(np.random.PCG64(seed))
    b8 = rng.dirichlet(np.ones(18), size=(8, 900))
    q_c = rng.dirichlet(np.ones(18), size=900)
    q_n = rng.dirichlet(np.ones(18), size=900)
    return {
        "status": "R10_ARCHIVED_REPLAY_VERIFIED",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "dev_ids": np.asarray([f"dev-{index:04d}" for index in range(900)]),
        "b8_members": b8,
        "q_C": q_c,
        "q_N": q_n,
    }


class _SyntheticFitter:
    def __init__(self, voter: str, *, attach_carrier: bool = True):
        self.voter = voter
        self.attach_carrier = attach_carrier
        self.code_sha256 = hashlib.sha256(f"code:{voter}".encode()).hexdigest()
        self.config_sha256 = hashlib.sha256(f"config:{voter}".encode()).hexdigest()
        self.p1_ids = tuple(f"p1-fit-{index:04d}" for index in range(2466))
        self.p2_ids = tuple(f"p2-fit-{index:04d}" for index in range(767))

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        *,
        row_ids: tuple[str, ...],
        prompt_ids: tuple[str, ...],
        context: dict[str, object],
    ) -> track_f.SplitFitArtifact:
        centroids = np.vstack(
            [train_features[train_labels == label].mean(axis=0) for label in range(18)]
        )
        digest = hashlib.sha256()
        digest.update(np.ascontiguousarray(train_features).tobytes())
        digest.update(np.ascontiguousarray(train_labels).tobytes())
        digest.update(json.dumps(list(row_ids), separators=(",", ":")).encode())
        digest.update(json.dumps(list(prompt_ids), separators=(",", ":")).encode())
        model_sha = digest.hexdigest()
        carrier_sha = model_sha if self.attach_carrier else None
        children = (
            tuple(hashlib.sha256(f"h02-seed-{seed}-{model_sha}".encode()).hexdigest() for seed in (20261207, 20261208))
            if self.voter == track_f.VOTERS[2]
            else ()
        )
        return track_f.SplitFitArtifact(
            model=centroids,
            model_sha256=model_sha,
            fitter_code_sha256=self.code_sha256,
            config_sha256=self.config_sha256,
            carrier_sha256=carrier_sha,
            seed_child_sha256=children,
            seed_child_seeds=(20261207, 20261208) if self.voter == track_f.VOTERS[2] else (),
            fit_ids=tuple(row_ids),
            external_fit_ids=(*self.p1_ids, *self.p2_ids),
            external_fit_ids_by_source={"p1": self.p1_ids, "p2": self.p2_ids},
        )

    def predict(
        self,
        artifact: track_f.SplitFitArtifact,
        target_features: np.ndarray,
        *,
        row_ids: tuple[str, ...],
        prompt_ids: tuple[str, ...],
        context: dict[str, object],
    ) -> np.ndarray:
        logits = target_features @ artifact.model.T * 6.0
        return _softmax(logits)


def _panel_inputs() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, list[str], list[str], dict[str, _SyntheticFitter]]:
    rng = np.random.Generator(np.random.PCG64(20261208))
    labels = np.tile(np.arange(18, dtype=np.int64), 50)
    prompt_ids = [f"prompt-{index // 18:02d}" for index in range(900)]
    folds = np.repeat(np.arange(50, dtype=np.int64) % 5, 18)
    row_ids = [f"dev-row-{index:04d}" for index in range(900)]
    base = np.eye(18, 6, dtype=np.float64)[labels]
    features = {
        voter: base + rng.normal(0.0, 0.15 + voter_index * 0.04, size=base.shape)
        for voter_index, voter in enumerate(track_f.VOTERS)
    }
    fitters = {voter: _SyntheticFitter(voter) for voter in track_f.VOTERS}
    return features, labels, folds, row_ids, prompt_ids, fitters


class R10FAnchorPoolTests(unittest.TestCase):
    def test_f01_clip_geometric_parity_and_f02_equal_unique_weights(self) -> None:
        replay = _synthetic_replay()
        labels = np.arange(900, dtype=np.int64) % 18
        result = track_f.build_deduplicated_anchor_pools(
            replay,
            labels=labels,
            label_ids=replay["dev_ids"],
        )
        self.assertLess(
            result["diagnostics"]["F01_vs_clipped_geometric_C9_Row10_B8"]["max_abs_diff"],
            1e-12,
        )
        np.testing.assert_array_equal(result["F02_weights"], np.full(10, 0.1))
        members = [np.asarray(item, dtype=np.float64) for item in replay["b8_members"]]
        qc = np.asarray(replay["q_C"], dtype=np.float64)
        qn = np.asarray(replay["q_N"], dtype=np.float64)
        expected_logits = (
            sum(np.log(np.clip(item, track_f.EPS, 1.0)) for item in members)
            + np.log(np.clip(qc, track_f.EPS, 1.0))
            + np.log(np.clip(qn, track_f.EPS, 1.0))
        ) / 10.0
        np.testing.assert_allclose(result["F02"], _softmax(expected_logits), atol=1e-14, rtol=0)
        self.assertEqual(result["diagnostics"]["oracle_union"]["label"], "ORACLE_DIAGNOSTIC_ONLY")
        self.assertIn("pairwise_rescue_loss", result["diagnostics"])

    def test_anchor_pool_rejects_unverified_or_misaligned_replay(self) -> None:
        replay = _synthetic_replay()
        replay["status"] = "UNVERIFIED"
        with self.assertRaises(ValueError):
            track_f.build_deduplicated_anchor_pools(
                replay,
                labels=np.arange(900) % 18,
                label_ids=replay["dev_ids"],
            )
        replay = _synthetic_replay()
        with self.assertRaises(ValueError):
            track_f.build_deduplicated_anchor_pools(
                replay,
                labels=np.arange(900) % 18,
                label_ids=["wrong-id"] * 900,
            )


class R10FCalibrationTests(unittest.TestCase):
    def test_joint_optimizer_uses_bounds_penalty_and_finds_auxiliary_signal(self) -> None:
        rng = np.random.Generator(np.random.PCG64(91))
        labels = np.tile(np.arange(18, dtype=np.int64), 40)
        anchor_logits = rng.normal(0.0, 0.2, size=(len(labels), 18))
        anchor_logits[np.arange(len(labels)), labels] += 0.8
        anchor = _softmax(anchor_logits)
        informative_logits = rng.normal(0.0, 0.15, size=(len(labels), 18))
        informative_logits[np.arange(len(labels)), labels] += 2.2
        informative = _softmax(informative_logits)
        fitted = track_f.fit_joint_ab(anchor, informative, labels)
        self.assertGreater(fitted["B"], 0.0)
        self.assertGreaterEqual(fitted["A"], 0.5)
        self.assertLessEqual(fitted["A"], 1.5)
        self.assertGreaterEqual(fitted["B"], 0.0)
        self.assertLessEqual(fitted["B"], 0.25)
        self.assertEqual(fitted["rho"], 0.05)
        self.assertAlmostEqual(fitted["objective"], fitted["inner_mean_nll"] + fitted["penalty"], places=12)
        self.assertLessEqual(fitted["projected_gradient_inf"], 1e-7)

        noise = np.full_like(anchor, 1.0 / 18.0)
        noise_fit = track_f.fit_joint_ab(anchor, noise, labels)
        self.assertAlmostEqual(noise_fit["B"], 0.0, places=12)
        temperature = track_f.fit_temperature_a(anchor, labels)
        self.assertEqual(temperature["B"], 0.0)
        self.assertGreaterEqual(temperature["A"], 0.5)
        self.assertLessEqual(temperature["A"], 1.5)


class R10FNestedPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        inputs = _panel_inputs()
        cls.features, cls.labels, cls.folds, cls.row_ids, cls.prompt_ids, cls.fitters = inputs
        cls.prompt_map = dict(zip(cls.row_ids, cls.prompt_ids))
        cls.labels_map = dict(zip(cls.row_ids, cls.labels.tolist()))
        cls.result = track_f.run_fresh_nested_panel(
            features_by_voter=cls.features,
            labels=cls.labels,
            folds=cls.folds,
            row_ids=cls.row_ids,
            prompt_ids=cls.prompt_ids,
            reference_p0_probabilities=np.full((900, 18), 1.0 / 18.0),
            reference_p0_ids=cls.row_ids,
            fitters=cls.fitters,
        )

    def test_exact_nested_fit_slice_counts_and_canonical_oof(self) -> None:
        self.assertEqual(self.result["fit_count"], 45)
        self.assertEqual(self.result["directed_slice_count"], 60)
        self.assertEqual(self.result["provenance_verification"]["status"], "R10_F_PROVENANCE_VERIFIED")
        self.assertEqual(self.result["pre_calibration_verification"]["status"], "R10_F_PRECALIBRATION_PROVENANCE_VERIFIED")
        self.assertEqual(self.result["pre_calibration_verification"]["carrier_fits"], 45)
        self.assertEqual(set(self.result["readouts"]), set(track_f.READOUTS))
        for readout in track_f.READOUTS:
            frame = self.result["oof_frames"][readout]
            expected = [
                "id",
                "prompt_id",
                "fold",
                "model",
                *(f"p_{index:02d}" for index in range(18)),
                *(f"prob_{label}" for label in contracts.CANONICAL_LABELS),
                "scope_tag",
                "submission_clearance",
            ]
            self.assertEqual(list(frame.columns), expected)
            np.testing.assert_allclose(frame[[f"p_{index:02d}" for index in range(18)]].sum(axis=1), 1.0)
        self.assertEqual(
            self.result["full_b8_joint_calibration"]["status"],
            "FIXED_ONLY / UNAVAILABLE_NO_NESTED_B8",
        )
        self.assertIn("delta_nll", self.result["p0_comparison_only"]["readouts"][track_f.READOUT_JOINT])
        self.assertIn(self.result["complementarity_gate"]["status"], {"PASS", "REJECT_COMPLEMENTARITY"})

    def test_outer_heldout_labels_and_features_do_not_change_fit_hashes(self) -> None:
        changed_features = {key: value.copy() for key, value in self.features.items()}
        changed_labels = self.labels.copy()
        heldout = self.folds == 0
        for voter in track_f.VOTERS:
            changed_features[voter][heldout] += 123.0
        changed_labels[heldout] = (changed_labels[heldout] + 1) % 18
        second = track_f.run_fresh_nested_panel(
            features_by_voter=changed_features,
            labels=changed_labels,
            folds=self.folds,
            row_ids=self.row_ids,
            prompt_ids=self.prompt_ids,
            reference_p0_probabilities=np.full((900, 18), 1.0 / 18.0),
            reference_p0_ids=self.row_ids,
            fitters=self.fitters,
        )
        protected = [
            key
            for key, record in self.result["fit_records"].items()
            if 0 in record["excluded_folds"]
        ]
        self.assertGreater(len(protected), 0)
        for key in protected:
            self.assertEqual(self.result["fit_hashes"][key], second["fit_hashes"][key])

    def test_provenance_json_round_trip_has_native_metadata_and_verified_digests(self) -> None:
        dag = self.result["provenance_dag"]
        encoded = dag.to_json()
        self.assertEqual(json.loads(encoded), dag.to_dict())
        restored = track_f.ProvenanceDAG.from_json(encoded)
        self.assertEqual(
            track_f.verify_r10_provenance_dag(
                restored,
                logits_by_node=self.result["logits_payloads"],
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )["directed_inner_slices"],
            60,
        )
        self.assertEqual(
            track_f.verify_r10_provenance_dag(
                restored,
                logits_by_node=self.result["logits_payloads"],
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )["carrier_fits"],
            45,
        )
        with self.assertRaises(ValueError):
            track_f.verify_r10_provenance_dag(
                restored,
                logits_by_node=None,
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )

    def test_two_carrier_voter_roster_is_consistent_and_full(self) -> None:
        fitters = dict(self.fitters)
        fitters[track_f.VOTERS[0]] = _SyntheticFitter(track_f.VOTERS[0], attach_carrier=False)
        result = track_f.run_fresh_nested_panel(
            features_by_voter=self.features,
            labels=self.labels,
            folds=self.folds,
            row_ids=self.row_ids,
            prompt_ids=self.prompt_ids,
            reference_p0_probabilities=np.full((900, 18), 1.0 / 18.0),
            reference_p0_ids=self.row_ids,
            fitters=fitters,
        )
        self.assertEqual(result["provenance_verification"]["carrier_fits"], 30)
        self.assertEqual(set(result["provenance_verification"]["carrier_voters"]), set(track_f.VOTERS[1:]))

    def test_precalibration_verification_rejects_tampered_slice_before_optimizer(self) -> None:
        real_verify = track_f.verify_r10_provenance_dag

        def tamper_and_verify(dag: track_f.ProvenanceDAG, **kwargs: object) -> dict[str, object]:
            if kwargs.get("phase") == "pre_calibration":
                next(node for node in dag.nodes if node["node_type"] == "directed_inner_slice")["source"] = "global_oof"
            return real_verify(dag, **kwargs)

        with (
            mock.patch.object(track_f, "verify_r10_provenance_dag", side_effect=tamper_and_verify) as verifier,
            mock.patch.object(track_f, "fit_joint_ab", side_effect=AssertionError("optimizer ran")) as joint,
            mock.patch.object(track_f, "fit_temperature_a", side_effect=AssertionError("optimizer ran")) as temp,
        ):
            with self.assertRaisesRegex(ValueError, "Foreign OOF"):
                track_f.run_fresh_nested_panel(
                    features_by_voter=self.features,
                    labels=self.labels,
                    folds=self.folds,
                    row_ids=self.row_ids,
                    prompt_ids=self.prompt_ids,
                    reference_p0_probabilities=np.full((900, 18), 1.0 / 18.0),
                    reference_p0_ids=self.row_ids,
                    fitters=self.fitters,
                )
        verifier.assert_called_once()
        joint.assert_not_called()
        temp.assert_not_called()

    def test_full_d2_fit_ids_are_recorded_and_verified(self) -> None:
        dag = self.result["provenance_dag"]
        outer_fit = next(node for node in dag.nodes if node["node_type"] == "outer_fit")
        self.assertEqual(len(outer_fit["fit_ids"]), 720)
        self.assertEqual(len(outer_fit["external_fit_ids"]), 2466 + 767)
        self.assertEqual(len(outer_fit["external_fit_ids_by_source"]["p1"]), 2466)
        self.assertEqual(len(outer_fit["external_fit_ids_by_source"]["p2"]), 767)
        self.assertTrue(outer_fit["model_sha256"])
        self.assertTrue(outer_fit["carrier_sha256"])

        tampered = copy.deepcopy(dag)
        tampered_fit = next(node for node in tampered.nodes if node["node_type"] == "inner_pair_fit")
        tampered_fit["external_fit_ids"][0] = "unregistered-external-row"
        with self.assertRaises(ValueError):
            track_f.verify_r10_provenance_dag(
                tampered,
                logits_by_node=self.result["logits_payloads"],
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )

    def test_provenance_rejects_foreign_oof_missing_slice_and_contaminated_ancestor(self) -> None:
        payloads = self.result["logits_payloads"]

        foreign = copy.deepcopy(self.result["provenance_dag"])
        next(node for node in foreign.nodes if node["node_type"] == "outer_prediction")["source"] = "global_oof"
        with self.assertRaisesRegex(ValueError, "Foreign OOF"):
            track_f.verify_r10_provenance_dag(
                foreign,
                logits_by_node=payloads,
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )

        missing = copy.deepcopy(self.result["provenance_dag"])
        missing_node = next(node for node in missing.nodes if node["node_type"] == "directed_inner_slice")
        missing.nodes = [node for node in missing.nodes if node["node_id"] != missing_node["node_id"]]
        missing_payloads = {key: value for key, value in payloads.items() if key != missing_node["node_id"]}
        with self.assertRaises(ValueError):
            track_f.verify_r10_provenance_dag(
                missing,
                logits_by_node=missing_payloads,
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )

        contaminated = copy.deepcopy(self.result["provenance_dag"])
        pair_fit = next(node for node in contaminated.nodes if node["node_type"] == "inner_pair_fit")
        pair_fit["training_folds"].append(pair_fit["excluded_folds"][0])
        with self.assertRaises(ValueError):
            track_f.verify_r10_provenance_dag(
                contaminated,
                logits_by_node=payloads,
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )

        mismatched = dict(payloads)
        first_payload = next(iter(mismatched))
        mismatched[first_payload] = mismatched[first_payload].copy()
        mismatched[first_payload][0, 0] += 1.0
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            track_f.verify_r10_provenance_dag(
                self.result["provenance_dag"],
                logits_by_node=mismatched,
                prompt_ids_by_row_id=self.prompt_map,
                labels_by_row_id=self.labels_map,
            )

    def test_fresh_panel_rejects_global_oof_source_scope(self) -> None:
        with self.assertRaises(ValueError):
            track_f.run_fresh_nested_panel(
                features_by_voter=self.features,
                labels=self.labels,
                folds=self.folds,
                row_ids=self.row_ids,
                prompt_ids=self.prompt_ids,
                reference_p0_probabilities=np.full((900, 18), 1.0 / 18.0),
                reference_p0_ids=self.row_ids,
                fitters=self.fitters,
                source_scope="global_oof",
            )


class R10FSafetyTests(unittest.TestCase):
    def test_ast_has_no_forbidden_imports_or_deletion_calls(self) -> None:
        source_path = PROJECT_ROOT / "src/whatsllm/experiments/r10/track_f_fusion.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        forbidden = {
            "pick" + "le",
            "job" + "lib",
            "un" + "link",
            "re" + "move",
            "r" + "mtree",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertFalse(any(alias.name.split(".")[0].casefold() in forbidden for alias in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or "").split(".")[0].casefold(), forbidden)
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id.casefold(), forbidden)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr.casefold(), forbidden)
                elif isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id.casefold(), forbidden)


if __name__ == "__main__":
    unittest.main()
