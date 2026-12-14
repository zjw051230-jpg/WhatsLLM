from __future__ import annotations

import ast
import copy
import inspect
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from whatsllm.experiments.r08 import mixer, nested
from whatsllm.experiments.r09 import contracts
from whatsllm.experiments.r09 import track_d_convergence as track_d


def _make_model(gate_mode: str, seed: int = 81) -> mixer.MixerReadoutModel:
    torch.manual_seed(seed)
    return mixer.MixerReadoutModel(
        mixer.LayerwiseStyleMixer(contracts.BACKBONE_ORDER, gate_mode=gate_mode)
    )


def _unit_operator(dimension: int = 1024) -> track_d.WholeSoftNAP:
    direction = np.zeros((dimension, 1), dtype=np.float64)
    direction[0, 0] = 2**-0.5
    direction[256, 0] = 2**-0.5
    return track_d.WholeSoftNAP(direction, np.asarray([0.6]), np.zeros(dimension))


def _complete_test_dag(
    fold_ids: dict[int, list[str]], *, voter: str = "D04", labels_by_id: dict[str, int] | None = None,
    logit_scale: float = 1.0, wrong: bool = False,
) -> track_d.ProvenanceDAG:
    dag = track_d.ProvenanceDAG()
    row_to_fold = {row_id: fold for fold, values in fold_ids.items() for row_id in values}
    row_prompts = {row_id: f"prompt-{row_id}" for row_id in row_to_fold}
    direction_records: dict[tuple[int, int], dict[str, str]] = {}
    ancestor_cache: dict[tuple[int, ...], list[dict[str, str]]] = {}

    def fitted_ancestors(excluded: list[int], fit_ids: list[str], fit_prompts: list[str]) -> list[dict[str, str]]:
        key = tuple(excluded)
        if key in ancestor_cache:
            return ancestor_cache[key]
        fit_folds = sorted(set(range(5)) - set(excluded))
        common = dict(
            voter=voter, excluded_folds=excluded, target_fold=None, fit_ids=fit_ids,
            fit_prompts=fit_prompts, pred_ids=[], pred_prompts=[], fit_folds=fit_folds,
            seed=20261207,
        )
        def fitted_metadata(component: str) -> dict[str, str]:
            return {
                "expected_external_ids": [],
                "fit_artifact_sha256": nested._hash_value({"component": component, "excluded": key, "voter": voter}),
                "fit_producer": "synthetic_test_fitter",
            }
        carrier = dag.add_node(
            **common, scope_kind="carrier_fit", parent_digests=[],
            artifact_payload={"carrier": key, "voter": voter},
            metadata=fitted_metadata("carrier"),
        )
        operator = dag.add_node(
            **common, scope_kind="nap_operator_fit", parent_digests=[carrier["artifact_sha256"]],
            artifact_payload={"operator": key, "voter": voter},
            metadata=fitted_metadata("operator"),
        )
        gates = dag.add_node(
            **common, scope_kind="gates_fit", parent_digests=[carrier["artifact_sha256"]],
            artifact_payload={"gates": key, "voter": voter},
            metadata=fitted_metadata("gates"),
        )
        mlp = dag.add_node(
            **common, scope_kind="mlp_fit",
            parent_digests=[carrier["artifact_sha256"], operator["artifact_sha256"], gates["artifact_sha256"]],
            artifact_payload={"mlp": key, "voter": voter},
            metadata=fitted_metadata("mlp"),
        )
        ancestor_cache[key] = [carrier, operator, gates, mlp]
        return ancestor_cache[key]

    for low in range(5):
        for high in range(low + 1, 5):
            excluded = [low, high]
            fit_ids = sorted(row_id for fold, values in fold_ids.items() if fold not in excluded for row_id in values)
            fit_prompts = [row_prompts[row_id] for row_id in fit_ids]
            ancestors = fitted_ancestors(excluded, fit_ids, fit_prompts)
            pair_node = dag.add_node(
                voter=voter, scope_kind="inner_pair_fit", excluded_folds=excluded,
                target_fold=None, fit_ids=fit_ids, fit_prompts=fit_prompts, pred_ids=[], pred_prompts=[],
                fit_folds=sorted(set(range(5)) - set(excluded)), seed=20261207,
                parent_digests=[node["artifact_sha256"] for node in ancestors], artifact_payload={"pair": excluded, "voter": voter},
                metadata={
                    "pair_code": track_d.exclusion_pair_code(low, high), "expected_external_ids": [],
                    "fit_artifact_sha256": nested._hash_value({"pair_fit": excluded, "voter": voter}),
                    "fit_producer": "synthetic_test_fitter",
                },
            )
            for target in excluded:
                outer = high if target == low else low
                pred_ids = sorted(fold_ids[target])
                y = np.asarray([(labels_by_id or {}).get(row_id, index % 18)
                                for index, row_id in enumerate(pred_ids)], dtype=np.int64)
                logits = np.full((len(pred_ids), 18), -0.25, dtype=np.float64)
                predicted = (y + 1) % 18 if wrong else y
                logits[np.arange(len(pred_ids)), predicted] = logit_scale
                digest = nested.canonical_logits_sha256(logits)
                node = dag.add_node(
                    voter=voter, scope_kind="directed_inner_slice", excluded_folds=excluded,
                    target_fold=target, fit_ids=fit_ids, fit_prompts=fit_prompts,
                    pred_ids=pred_ids, pred_prompts=[row_prompts[row_id] for row_id in pred_ids],
                    fit_folds=sorted(set(range(5)) - set(excluded)), seed=20261207,
                    parent_digests=[pair_node["artifact_sha256"]],
                    artifact_payload={"logits_fp64": logits},
                    metadata={"outer_fold": outer, "pair_code": track_d.exclusion_pair_code(low, high),
                              "logits_sha256": digest, "logits": logits,
                              "fit_set_sha256": track_d._array_sha256(np.asarray(fit_ids, dtype="U")),
                              "expected_external_ids": []},
                )
                direction_records[(outer, target)] = {voter: node["artifact_sha256"]}
    for outer in range(5):
        fit_ids = sorted(row_id for fold, values in fold_ids.items() if fold != outer for row_id in values)
        fit_prompts = [row_prompts[row_id] for row_id in fit_ids]
        ancestors = fitted_ancestors([outer], fit_ids, fit_prompts)
        fit_node = dag.add_node(
            voter=voter, scope_kind="outer_fit", excluded_folds=[outer], target_fold=None,
            fit_ids=fit_ids, fit_prompts=fit_prompts, pred_ids=[], pred_prompts=[],
            fit_folds=sorted(set(range(5)) - {outer}), seed=20261207,
            parent_digests=[node["artifact_sha256"] for node in ancestors], artifact_payload={"outer_fit": outer, "voter": voter},
            metadata={
                "outer_fold": outer, "expected_external_ids": [],
                "fit_artifact_sha256": nested._hash_value({"outer_fit": outer, "voter": voter}),
                "fit_producer": "synthetic_test_fitter",
            },
        )
        pred_ids = sorted(fold_ids[outer])
        y = np.asarray([(labels_by_id or {}).get(row_id, index % 18)
                        for index, row_id in enumerate(pred_ids)], dtype=np.int64)
        logits = np.full((len(pred_ids), 18), -0.25, dtype=np.float64)
        predicted = (y + 1) % 18 if wrong else y
        logits[np.arange(len(pred_ids)), predicted] = logit_scale
        dag.add_node(
            voter=voter, scope_kind="outer_prediction", excluded_folds=[outer], target_fold=outer,
            fit_ids=fit_ids, fit_prompts=fit_prompts, pred_ids=pred_ids,
            pred_prompts=[row_prompts[row_id] for row_id in pred_ids],
            fit_folds=sorted(set(range(5)) - {outer}), seed=20261207,
            parent_digests=[fit_node["artifact_sha256"]], artifact_payload={"outer_logits": logits},
            metadata={"outer_fold": outer, "logits_sha256": nested.canonical_logits_sha256(logits),
                      "expected_external_ids": []},
        )
    for (outer, target), digests in sorted(direction_records.items()):
        dag.add_directed_slice(
            outer_fold=outer, target_fold=target, ids=fold_ids[target],
            prediction_digests=digests, pair_code=track_d.exclusion_pair_code(outer, target),
        )
    return dag


def _candidate_bundle(
    registry_id: str, track: str, fold_ids: dict[int, list[str]], labels_by_id: dict[str, int],
    *, logit_scale: float = 1.0, wrong: bool = False,
) -> dict[str, object]:
    inner: dict[int, dict[str, object]] = {}
    outer: dict[int, dict[str, object]] = {}
    for fold in range(5):
        inner_ids = [row_id for other, values in fold_ids.items() if other != fold for row_id in values]
        outer_ids = list(fold_ids[fold])
        for destination, values in ((inner, inner_ids), (outer, outer_ids)):
            ordered = sorted(values)
            y = np.asarray([labels_by_id[row_id] for row_id in ordered], dtype=np.int64)
            logits = np.full((len(ordered), 18), -0.25, dtype=np.float64)
            predicted = (y + 1) % 18 if wrong else y
            logits[np.arange(len(ordered)), predicted] = logit_scale
            destination[fold] = {"ids": ordered, "labels": y, "logits": logits}
    return {
        "registry_id": registry_id, "track": track, "inner": inner, "outer": outer,
        "provenance_dag": _complete_test_dag(
            fold_ids, voter=registry_id, labels_by_id=labels_by_id,
            logit_scale=logit_scale, wrong=wrong,
        ),
    }


def _callback_fit_dag(kwargs: dict[str, object], fit_artifacts: dict[str, str]) -> track_d.ProvenanceDAG:
    row_ids = np.asarray(kwargs["fit_row_ids"], dtype=object).astype(str)
    prompts = np.asarray(kwargs["fit_prompt_keys"], dtype=object).astype(str)
    pools = np.asarray(kwargs["fit_row_pools"], dtype=object)
    arm = str(kwargs["arm"])
    seed, code = int(kwargs["seed"]), int(kwargs["code"])
    pair = kwargs.get("pair")
    excluded = tuple(map(int, pair)) if pair is not None else (int(kwargs["outer_fold"]),)
    carrier_mask = pools != "p2"
    p1_mask, p2_mask = pools == "p1", pools == "p2"
    no14b = arm == track_d.NO14B_ARM
    return track_d._build_fit_provenance_dag(
        voter=f"{arm}_s{seed}",
        carrier_voter=f"Dshared_{'3b' if no14b else '4b'}_s{seed}",
        excluded_folds=excluded, seed=seed, code=code,
        fit_ids=row_ids, fit_prompts=prompts,
        carrier_fit_ids=row_ids[carrier_mask], carrier_fit_prompts=prompts[carrier_mask],
        p1_ids=row_ids[p1_mask], p2_ids=row_ids[p2_mask], fit_artifacts=fit_artifacts,
    )


class _TorchNAP(nn.Module):
    def __init__(self, operator: track_d.WholeSoftNAP) -> None:
        super().__init__()
        self.register_buffer("mu", torch.tensor(operator.mu, dtype=torch.float32))
        self.register_buffer("U", torch.tensor(operator.U, dtype=torch.float32))
        self.register_buffer("a", torch.tensor(operator.a, dtype=torch.float32))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        delta = values - self.mu
        return self.mu + delta - ((delta @ self.U) * self.a) @ self.U.T


class TestTrackDConvergence(unittest.TestCase):
    def test_matched_seeds_masks_initialization_and_zero_gate_parity(self) -> None:
        self.assertEqual(track_d.exclusion_pair_code(1, 3), track_d.exclusion_pair_code(3, 1))
        self.assertEqual(track_d.seed_schedule(20261207, 2),
                         {"preprocessing": 20261209, "head": 20261227, "atom_mask": 20261227})
        head_seed = track_d.seed_schedule(20261207, 2)["head"]
        self.assertEqual(
            track_d.matched_initialization_digest(head_seed, gate_mode="uniform"),
            track_d.matched_initialization_digest(head_seed, gate_mode="learned"),
        )
        uniform = _make_model("uniform")
        learned = _make_model("learned")
        rng = np.random.default_rng(19)
        atoms = {
            name: rng.normal(size=(3, 15, width)).astype(np.float32)
            for name, width in zip(contracts.BACKBONE_ORDER, (256, 256, 256, 256), strict=True)
        }
        mask_a = mixer.sample_atom_masks(3, contracts.BACKBONE_ORDER, 15, rng=np.random.default_rng(811))
        mask_b = mixer.sample_atom_masks(3, contracts.BACKBONE_ORDER, 15, rng=np.random.default_rng(811))
        for name in contracts.BACKBONE_ORDER:
            np.testing.assert_array_equal(mask_a[name], mask_b[name])
        difference = track_d.verify_zero_gate_parity(
            uniform, learned, atoms, mask_a, operator_fn=_TorchNAP(_unit_operator()), seed=44,
        )
        self.assertLessEqual(difference, 1e-6)

    def test_post_mixer_cross_block_transport_spectrum_and_p2_invariance(self) -> None:
        direction = np.asarray([[1.0], [0.0], [1.0], [0.0]], dtype=np.float64) / np.sqrt(2.0)
        operator = track_d.WholeSoftNAP(direction, np.asarray([0.75]), np.zeros(4))
        carrier = np.asarray([[1.0, 0.0, -1.0, 0.0]], dtype=np.float64)
        post = track_d.apply_whole_soft_nap(operator, carrier)
        np.testing.assert_allclose(operator.spectrum, np.asarray([0.25, 1.0, 1.0, 1.0]))
        self.assertTrue(np.all((operator.spectrum >= 0.25) & (operator.spectrum <= 1.0)))
        first_block, second_block = carrier[:, :2], carrier[:, 2:]
        u_first = direction[:2] / np.linalg.norm(direction[:2])
        u_second = direction[2:] / np.linalg.norm(direction[2:])
        pre = np.concatenate((first_block - ((first_block @ u_first) * 0.75) @ u_first.T,
                              second_block - ((second_block @ u_second) * 0.75) @ u_second.T), axis=1)
        self.assertGreater(float(np.max(np.abs(post - pre))), 0.1)
        self.assertFalse(np.allclose(post, post / np.maximum(np.linalg.norm(post, axis=1, keepdims=True), 1e-12)))

        rng = np.random.default_rng(713)
        carrier = rng.normal(size=(54, 1024)).astype(np.float64)
        labels = np.tile(np.arange(18), 3)
        prompts = np.repeat(("official", "p1", "p2"), 18)
        pools = np.repeat(("official", "p1", "p2"), 18)
        official = np.arange(18)
        p1 = np.arange(18, 36)
        fit_carrier_before = carrier[np.r_[official, p1]].copy()

        def identity_fit(scatter: object, *, arm: str) -> SimpleNamespace:
            return SimpleNamespace(U=np.empty((1024, 0)), a=np.empty(0), mu=scatter.mu.copy())

        with patch.object(track_d.bounded, "fit_bounded_operator", side_effect=identity_fit):
            before = track_d.fit_whole_soft_nap_from_uniform_carrier(
                carrier, labels, prompts, pools, official_train_indices=official, p1_indices=p1,
                fit_ids=tuple(f"fit-{index}" for index in range(36)),
            )
            carrier[36:] = 9.0e6
            after = track_d.fit_whole_soft_nap_from_uniform_carrier(
                carrier, labels, prompts, pools, official_train_indices=official, p1_indices=p1,
                fit_ids=tuple(f"fit-{index}" for index in range(36)),
            )
        np.testing.assert_array_equal(fit_carrier_before, carrier[np.r_[official, p1]])
        np.testing.assert_array_equal(before.U, after.U)
        np.testing.assert_array_equal(before.a, after.a)
        np.testing.assert_array_equal(before.mu, after.mu)
        np.testing.assert_array_equal(before.scatter.P, after.scatter.P)
        np.testing.assert_array_equal(before.scatter.W, after.scatter.W)
        self.assertEqual(before.fit_carrier_sha256, after.fit_carrier_sha256)

    def test_no14b_inference_independence_and_singleton_batch_parity(self) -> None:
        model = _make_model("learned", seed=7)
        rng = np.random.default_rng(7)
        atoms = {
            name: rng.normal(size=(4, 15, width)).astype(np.float32)
            for name, width in zip(contracts.BACKBONE_ORDER, (256, 256, 256, 256), strict=True)
        }
        operator = _unit_operator()
        batch = track_d.score_no14b_inference(model, atoms, operator)
        single = np.concatenate([
            track_d.score_no14b_inference(
                model, {name: values[row:row + 1] for name, values in atoms.items()}, operator,
            ) for row in range(4)
        ])
        self.assertLessEqual(float(np.max(np.abs(batch - single))), 1e-6)
        altered = {name: value.copy() for name, value in atoms.items()}
        altered[contracts.BACKBONE_ORDER[-1]] += rng.normal(size=altered[contracts.BACKBONE_ORDER[-1]].shape).astype(np.float32) * 50
        independent = track_d.score_no14b_inference(model, altered, operator)
        np.testing.assert_allclose(batch, independent, atol=1e-6, rtol=0.0)

    def test_bounded_temperature_and_exact_fixed_nine_voter_overlay(self) -> None:
        rng = np.random.default_rng(21)
        logits = rng.normal(size=(24, 18))
        labels = rng.integers(0, 18, size=24)
        temperature = nested.fit_inverse_temperature(logits, labels, u_min=0.2, u_max=4.0, steps=80)
        self.assertGreaterEqual(temperature, 0.2)
        self.assertLessEqual(temperature, 4.0)
        members = rng.random(size=(24, 8, 18))
        members /= members.sum(axis=2, keepdims=True)
        fresh = rng.normal(size=(24, 18))
        calibrated = track_d.pool_fixed_b8_overlay(members, fresh, inverse_temperature=temperature)
        raw = track_d.pool_fixed_b8_overlay(members, fresh, inverse_temperature=1.0)
        clipped = np.maximum(members, 1e-12)
        clipped /= clipped.sum(axis=2, keepdims=True)
        manual = track_d.softmax((np.log(clipped).sum(axis=1) + temperature * fresh) / 9.0)
        np.testing.assert_allclose(calibrated, manual, atol=1e-14, rtol=0.0)
        self.assertEqual(raw.shape, calibrated.shape)
        np.testing.assert_allclose(raw.sum(axis=1), np.ones(24), atol=1e-12)
        self.assertGreater(float(np.max(np.abs(raw - calibrated))), 1e-10)

    def test_provenance_dag_passes_and_fails_closed(self) -> None:
        fold_ids = {fold: [f"{fold}-{row}" for row in range(2)] for fold in range(5)}
        dag = _complete_test_dag(fold_ids)
        self.assertTrue(track_d.verify_r09_provenance_dag(dag, fold_ids, voters=("D04",)))

        global_oof = copy.deepcopy(dag.to_dict())
        next(node for node in global_oof["nodes"] if node["scope_kind"] == "directed_inner_slice")["metadata"]["source_scope"] = "global_oof"
        with self.assertRaises(ValueError):
            track_d.verify_r09_provenance_dag(global_oof, fold_ids, voters=("D04",))

        dangling_parent = copy.deepcopy(dag.to_dict())
        next(node for node in dangling_parent["nodes"] if node["scope_kind"] == "directed_inner_slice")["parent_digests"] = ["f" * 64]
        with self.assertRaises(ValueError):
            track_d.verify_r09_provenance_dag(dangling_parent, fold_ids, voters=("D04",))

        with self.assertRaises(ValueError):
            track_d.verify_r09_provenance_dag(dag, {**fold_ids, 0: ["0-0", "0-0"]}, voters=("D04",))

        wrong_fit = copy.deepcopy(dag.to_dict())
        pair_node = next(node for node in wrong_fit["nodes"] if node["scope_kind"] == "inner_pair_fit")
        pair_node["fit_ids"][0] = "0-0"
        pair_node["fit_ids"] = sorted(set(pair_node["fit_ids"]))
        pair_node["fit_ids_sha256"] = nested._hash_ids(pair_node["fit_ids"])
        with self.assertRaises(ValueError):
            track_d.verify_r09_provenance_dag(wrong_fit, fold_ids, voters=("D04",))

        contaminated = copy.deepcopy(dag.to_dict())
        root = dag.add_node(
            voter="ancestor", scope_kind="carrier_fit", excluded_folds=[2, 3], target_fold=None,
            fit_ids=sorted([*fold_ids[0], *fold_ids[1], *fold_ids[4]]),
            fit_prompts=sorted([f"prompt-{row_id}" for fold in (0, 1, 4) for row_id in fold_ids[fold]]),
            pred_ids=[], pred_prompts=[], fit_folds=[0, 1, 4], seed=5, parent_digests=[],
            artifact_payload={"carrier": "valid-for-2-3"}, metadata={
                "fit_artifact_sha256": nested._hash_value({"carrier": "valid-for-2-3"}),
                "fit_producer": "synthetic_test_fitter",
            },
        )
        contaminated["nodes"].append(dag.nodes[-1])
        target_pair = next(node for node in contaminated["nodes"] if node["scope_kind"] == "inner_pair_fit" and node["excluded_folds"] == [0, 1])
        target_pair["parent_digests"] = [root["artifact_sha256"]]
        with self.assertRaises(ValueError):
            track_d.verify_r09_provenance_dag(contaminated, fold_ids, voters=("D04",))

        unauthenticated = copy.deepcopy(dag.to_dict())
        pair_fit = next(node for node in unauthenticated["nodes"] if node["scope_kind"] == "inner_pair_fit")
        pair_fit["metadata"].pop("fit_artifact_sha256")
        with self.assertRaises(ValueError):
            track_d.verify_r09_provenance_dag(unauthenticated, fold_ids, voters=("D04",))

    def test_excluded_fold_perturbation_preserves_fitted_ancestors(self) -> None:
        fold_ids = {fold: [f"dev-{fold}-{row}" for row in range(4)] for fold in range(5)}
        row_ids = [row_id for fold in range(5) for row_id in fold_ids[fold]]
        labels = np.asarray([index % 4 for index in range(len(row_ids))], dtype=np.int64)
        fold_by_id = {row_id: fold for fold, values in fold_ids.items() for row_id in values}
        fold_by_row = np.asarray([fold_by_id[row_id] for row_id in row_ids], dtype=np.int64)
        prompts = np.asarray([f"prompt-{row_id}" for row_id in row_ids], dtype=object)
        roles = np.asarray(["official"] * len(row_ids), dtype=object)
        rng = np.random.default_rng(884)
        raw = rng.normal(size=(len(row_ids), 7)).astype(np.float64)
        base = {"synthetic": raw.copy()}

        def fit_from_fit_rows(**kwargs: object) -> dict[str, object]:
            carrier_features = np.asarray(kwargs["carrier_raw_by_backbone"]["synthetic"])
            fit_features = np.asarray(kwargs["fit_raw_by_backbone"]["synthetic"])
            carrier_digest = track_d._array_sha256(carrier_features)
            nap_digest = track_d._array_sha256(carrier_features * 2.0)
            model_digest = track_d._array_sha256(fit_features)
            logits = np.full((int(kwargs["score_count"]), 18), -0.5, dtype=np.float32)
            logits[:, 0] = 1.0
            artifacts = {
                "producer": "synthetic_excluded_fold_fitter",
                "carrier_sha256": carrier_digest,
                "nap_operator_sha256": nap_digest,
                "gates_sha256": model_digest,
                "mlp_sha256": model_digest,
                "model_sha256": model_digest,
            }
            return {
                "logits": logits,
                "fit_artifacts": artifacts,
                "fit_provenance_dag": _callback_fit_dag(kwargs, artifacts),
            }

        def run(features: np.ndarray) -> dict[str, object]:
            return track_d.run_track_d_convergence(
                {"synthetic": features}, labels, prompts, roles, roles, fold_by_row, row_ids,
                fit_fn=fit_from_fit_rows, strict_frozen_counts=False, run_no14b=False,
            )

        first = run(base["synthetic"])
        perturbed = base["synthetic"].copy()
        excluded_indices = np.asarray([index for index, row_id in enumerate(row_ids) if fold_by_id[row_id] == 0])
        perturbed[excluded_indices] += 1.0e6
        second = run(perturbed)

        def ancestors(result: dict[str, object], voter: str) -> set[str]:
            graph = result["provenance_dag"].to_dict()
            by_digest = {node["artifact_sha256"]: node for node in graph["nodes"]}
            root = next(node for node in graph["nodes"]
                        if node["scope_kind"] == "inner_pair_fit" and node["voter"] == voter
                        and node["excluded_folds"] == [0, 1])
            found: set[str] = set()
            pending = list(root["parent_digests"])
            while pending:
                digest = pending.pop()
                if digest in found:
                    continue
                found.add(digest)
                pending.extend(by_digest[digest]["parent_digests"])
            return found | {root["artifact_sha256"]}

        voter = "R09-D04_s20261207"
        self.assertEqual(ancestors(first, voter), ancestors(second, voter))
        first_slice = next(node for node in first["provenance_dag"].nodes
                           if node["scope_kind"] == "directed_inner_slice" and node["voter"] == voter
                           and node["metadata"]["outer_fold"] == 0 and node["target_fold"] == 1)
        second_slice = next(node for node in second["provenance_dag"].nodes
                            if node["scope_kind"] == "directed_inner_slice" and node["voter"] == voter
                            and node["metadata"]["outer_fold"] == 0 and node["target_fold"] == 1)
        self.assertEqual(first_slice["artifact_sha256"], second_slice["artifact_sha256"])

    def test_official_dev_alias_archived_b8_alignment_and_oof_exports(self) -> None:
        rng = np.random.default_rng(20261212)
        dev_ids = [f"dev-{index:04d}" for index in range(900)]
        p1_ids = [f"p1-{index:04d}" for index in range(2466)]
        p2_ids = [f"p2-{index:04d}" for index in range(767)]
        all_ids = [*dev_ids, *p1_ids, *p2_ids]
        cache_order = rng.permutation(len(all_ids))
        row_ids = [all_ids[index] for index in cache_order]
        dev_index_by_id = {row_id: index for index, row_id in enumerate(dev_ids)}
        labels_by_id = {row_id: index % 18 for index, row_id in enumerate(dev_ids)}
        labels_by_id.update({row_id: index % 18 for index, row_id in enumerate([*p1_ids, *p2_ids])})
        fold_by_id = {row_id: index // 180 for index, row_id in enumerate(dev_ids)}
        roles_by_id = {
            **{row_id: "official_dev" for row_id in dev_ids},
            **{row_id: "P1" for row_id in p1_ids},
            **{row_id: "P2" for row_id in p2_ids},
        }
        row_labels = np.asarray([labels_by_id[row_id] for row_id in row_ids], dtype=np.int64)
        row_pools = np.asarray([roles_by_id[row_id] for row_id in row_ids], dtype=object)
        source_groups = np.asarray([
            "official" if roles_by_id[row_id] == "official_dev" else roles_by_id[row_id].casefold()
            for row_id in row_ids
        ], dtype=object)
        folds = np.asarray([fold_by_id.get(row_id, -1) for row_id in row_ids], dtype=np.int64)
        prompts = np.asarray([f"synthetic::{row_id}" for row_id in row_ids], dtype=object)
        archive_order = rng.permutation(len(dev_ids))
        archive_ids = [dev_ids[index] for index in archive_order]
        archive_raw = rng.random((8, 900, 18))
        b8_archive = archive_raw / archive_raw.sum(axis=2, keepdims=True)

        def synthetic_fit(**kwargs: object) -> dict[str, object]:
            arm = str(kwargs["arm"])
            seed, code = int(kwargs["seed"]), int(kwargs["code"])
            no14b = arm == track_d.NO14B_ARM
            logits = np.tile(np.linspace(-0.4, 0.4, 18, dtype=np.float32),
                             (int(kwargs["score_count"]), 1))
            logits += np.float32(seed % 13) / 100.0
            artifacts: dict[str, str] = {
                "producer": "synthetic_archived_b8_fitter",
                "carrier_sha256": nested._hash_value({"seed": seed, "code": code, "no14b": no14b, "component": "carrier"}),
                "gates_sha256": nested._hash_value({"seed": seed, "code": code, "arm": arm, "component": "gates"}),
                "mlp_sha256": nested._hash_value({"seed": seed, "code": code, "arm": arm, "component": "mlp"}),
                "model_sha256": nested._hash_value({"seed": seed, "code": code, "arm": arm, "component": "model"}),
            }
            if arm in {"R09-D03", "R09-D04", track_d.NO14B_ARM}:
                artifacts["nap_operator_sha256"] = nested._hash_value(
                    {"seed": seed, "code": code, "no14b": no14b, "component": "nap"}
                )
            return {
                "logits": logits, "fit_artifacts": artifacts,
                "fit_provenance_dag": _callback_fit_dag(kwargs, artifacts),
            }

        result = track_d.run_track_d_convergence(
            {}, row_labels, prompts, source_groups, row_pools, folds, row_ids,
            b8_member_probabilities=b8_archive, b8_row_ids=archive_ids,
            fit_fn=synthetic_fit, strict_frozen_counts=True,
        )
        expected_names = {
            *track_d.ARMS, track_d.NO14B_ARM,
            "R09-D04__B8_overlay", "R09-D04_temp__B8_overlay",
        }
        self.assertEqual(set(result["oof_dataframes"]), expected_names)
        for name, frame in result["oof_dataframes"].items():
            self.assertEqual(len(frame), 900, name)
            self.assertEqual(frame["id"].tolist(), sorted(dev_ids), name)
            self.assertIn("scope_tag", frame.columns)
            self.assertIn("submission_clearance", frame.columns)
            self.assertTrue(all(f"prob_{label}" in frame.columns for label in contracts.LABELS))
            self.assertTrue(all(f"prob_{index}" in frame.columns for index in range(18)))
            self.assertTrue(all(f"logit_{index}" in frame.columns for index in range(18)))
            self.assertTrue(frame["scope_tag"].eq(contracts.SCOPE_TAG).all())
            self.assertTrue(frame["submission_clearance"].eq(contracts.SUBMISSION_CLEARANCE).all())

        archive_position = {row_id: position for position, row_id in enumerate(archive_ids)}
        for fold in range(5):
            target_ids = sorted(row_id for row_id in dev_ids if fold_by_id[row_id] == fold)
            member_rows = np.stack([
                b8_archive[:, archive_position[row_id], :] for row_id in target_ids
            ], axis=0)
            d04_logits = result["outer"][track_d.SEEDS[0]][fold]["R09-D04"]["logits"]
            expected_raw = track_d.pool_fixed_b8_overlay(member_rows, d04_logits, inverse_temperature=1.0)
            expected_temp = track_d.pool_fixed_b8_overlay(
                member_rows, d04_logits,
                inverse_temperature=result["inverse_temperature"][track_d.SEEDS[0]][fold],
            )
            np.testing.assert_allclose(
                result["overlay_readouts"]["R09-D04__B8_overlay"][fold], expected_raw,
            )
            np.testing.assert_allclose(
                result["overlay_readouts"]["R09-D04_temp__B8_overlay"][fold], expected_temp,
            )

    def test_synthetic_track_d_g_panel_and_static_ast_audit(self) -> None:
        fold_ids = {fold: [f"dev-{fold}-{row}" for row in range(4)] for fold in range(5)}
        row_ids = [row_id for fold in range(5) for row_id in fold_ids[fold]]
        labels = np.asarray([index % 4 for index in range(len(row_ids))], dtype=np.int64)
        label_by_id = dict(zip(row_ids, labels.tolist(), strict=True))
        fold_by_id = {row_id: fold for fold, values in fold_ids.items() for row_id in values}
        fold_by_row = np.asarray([fold_by_id[row_id] for row_id in row_ids], dtype=np.int64)
        prompts = np.asarray([f"prompt-{row_id}" for row_id in row_ids], dtype=object)
        row_pools = np.asarray(["official"] * len(row_ids), dtype=object)
        source_groups = row_pools.copy()

        def synthetic_fit(**kwargs: object) -> dict[str, object]:
            prediction = np.full((int(kwargs["score_count"]), 18), -0.5, dtype=np.float32)
            prediction[:, 0] = 1.5
            arm = str(kwargs["arm"])
            seed, code = int(kwargs["seed"]), int(kwargs["code"])
            no14b = arm == track_d.NO14B_ARM
            artifacts: dict[str, str] = {
                "producer": "synthetic_track_d_fitter",
                "carrier_sha256": nested._hash_value({"seed": seed, "code": code, "no14b": no14b, "component": "carrier"}),
                "gates_sha256": nested._hash_value({"seed": seed, "code": code, "arm": arm, "component": "gates"}),
                "mlp_sha256": nested._hash_value({"seed": seed, "code": code, "arm": arm, "component": "mlp"}),
                "model_sha256": nested._hash_value({"seed": seed, "code": code, "arm": arm, "component": "model"}),
            }
            if arm in {"R09-D03", "R09-D04", track_d.NO14B_ARM}:
                artifacts["nap_operator_sha256"] = nested._hash_value(
                    {"seed": seed, "code": code, "no14b": no14b, "component": "nap"}
                )
            return {
                "logits": prediction, "fit_artifacts": artifacts,
                "fit_provenance_dag": _callback_fit_dag(kwargs, artifacts),
            }

        rng = np.random.default_rng(912)
        b8 = rng.random(size=(len(row_ids), 8, 18))
        b8 /= b8.sum(axis=2, keepdims=True)
        d_result = track_d.run_track_d_convergence(
            {}, labels, prompts, source_groups, row_pools, fold_by_row, row_ids,
            b8_member_probabilities=b8, b8_row_ids=row_ids, fit_fn=synthetic_fit,
            strict_frozen_counts=False, run_no14b=True,
        )
        self.assertEqual(d_result["pair_fit_counts"]["R09-D04_s20261207"], 10)
        self.assertEqual(d_result["pair_fit_counts"]["R09-D04_s20261208"], 10)
        self.assertEqual(d_result["pair_fit_counts"]["R09-D03_s20261207"], 10)
        self.assertEqual(set(d_result["overlay_readouts"]), {"R09-D04__B8_overlay", "R09-D04_temp__B8_overlay"})
        for voter in ("R09-D04_s20261207", "R09-D04_s20261208"):
            lineage = d_result["provenance_dag_by_voter"][voter]
            voter_nodes = [node for node in lineage["nodes"] if node["voter"] == voter]
            self.assertEqual(sum(node["scope_kind"] == "inner_pair_fit" for node in voter_nodes), 10)
            self.assertEqual(sum(node["scope_kind"] == "directed_inner_slice" for node in voter_nodes), 20)
            self.assertEqual(sum(node["scope_kind"] == "outer_fit" for node in voter_nodes), 5)
            self.assertEqual(sum(node["scope_kind"] == "outer_prediction" for node in voter_nodes), 5)
            for node in voter_nodes:
                if node["scope_kind"] in {"inner_pair_fit", "outer_fit"}:
                    self.assertEqual(node["fit_ids_sha256"], nested._hash_ids(node["fit_ids"]))
                    self.assertTrue(node["parent_digests"])
                    self.assertTrue(node["metadata"]["fit_producer"])
                    self.assertEqual(len(node["metadata"]["fit_artifact_sha256"]), 64)
                if node["scope_kind"] == "directed_inner_slice":
                    self.assertEqual(node["pred_ids_sha256"], nested._hash_ids(node["pred_ids"]))
                    self.assertEqual(
                        node["metadata"]["logits_sha256"],
                        nested.canonical_logits_sha256(node["metadata"]["logits"]),
                    )
        for seed in track_d.SEEDS:
            for inverse_temperature in d_result["inverse_temperature"][seed].values():
                self.assertTrue(0.2 <= inverse_temperature <= 4.0)
        for fold in range(5):
            np.testing.assert_array_equal(
                d_result["overlay_readouts"]["R09-D04__B8_overlay"][fold].shape,
                d_result["overlay_readouts"]["R09-D04_temp__B8_overlay"][fold].shape,
            )
            held_out_ids = sorted(fold_ids[fold])
            row_lookup = {row_id: index for index, row_id in enumerate(row_ids)}
            member_rows = np.stack([b8[row_lookup[row_id]] for row_id in held_out_ids])
            fresh = d_result["outer"][track_d.SEEDS[0]][fold]["R09-D04"]["logits"]
            expected_raw = track_d.pool_fixed_b8_overlay(member_rows, fresh, inverse_temperature=1.0)
            expected_temp = track_d.pool_fixed_b8_overlay(
                member_rows, fresh, inverse_temperature=d_result["inverse_temperature"][track_d.SEEDS[0]][fold]
            )
            np.testing.assert_allclose(d_result["overlay_readouts"]["R09-D04__B8_overlay"][fold], expected_raw)
            np.testing.assert_allclose(d_result["overlay_readouts"]["R09-D04_temp__B8_overlay"][fold], expected_temp)
        self.assertEqual(len(d_result["provenance_dag"].directed_slices), 20)

        candidates = [
            _candidate_bundle("A02", "A", fold_ids, label_by_id),
            _candidate_bundle("C02", "C", fold_ids, label_by_id),
            _candidate_bundle("D04", "D", fold_ids, label_by_id),
        ]
        panel = track_d.run_g_r09_panel(
            candidates, fold_ids,
            outer_labels_by_fold={fold: [label_by_id[row_id] for row_id in fold_ids[fold]] for fold in range(5)},
            official_labels_by_id=label_by_id,
            expected_inner_rows=None,
        )
        self.assertEqual(panel["panel_name"], "G_r09_3voter")
        self.assertEqual(panel["roster_size"], 3)
        self.assertEqual(panel["predictor_names"], {
            "raw": "G_r09_3voter_raw", "temp": "G_r09_3voter_temp",
        })
        self.assertTrue(panel["provenance_dag_verified"])
        self.assertEqual(len(panel["provenance_dag"].directed_slices), 20)
        self.assertEqual(sum(node["scope_kind"] == "panel_selection_fit" for node in panel["provenance_dag"].nodes), 5)
        for fold in range(5):
            self.assertEqual(len(panel["folds"][fold]["loo_temp"]), 3)
            self.assertEqual(len(panel["folds"][fold]["loo_raw"]), 3)
            self.assertEqual(len(panel["folds"][fold]["registry_ids"]), 3)
            self.assertEqual(panel["folds"][fold]["G_r09_3voter_raw"].shape, (4, 18))
            self.assertEqual(panel["folds"][fold]["G_r09_3voter_temp"].shape, (4, 18))
            self.assertEqual(panel["folds"][fold]["best_single_temp"].shape, (4, 18))

        b01 = _candidate_bundle("B01", "B", fold_ids, label_by_id, logit_scale=3.0)
        b01.update({
            "eligible": True, "p1_gate_pass": True, "timing_pass": True, "ancestry_pass": True,
        })
        b02 = _candidate_bundle("B02", "B", fold_ids, label_by_id, wrong=True)
        b03 = _candidate_bundle("B03", "B", fold_ids, label_by_id, wrong=True)
        b02["eligible"] = True
        b03["eligible"] = True
        four_voter = track_d.run_g_r09_panel(
            [*candidates, b01, b02, b03], fold_ids,
            outer_labels_by_fold={fold: [label_by_id[row_id] for row_id in fold_ids[fold]] for fold in range(5)},
            official_labels_by_id=label_by_id,
            expected_inner_rows=None,
        )
        self.assertEqual(four_voter["panel_name"], "G_r09")
        self.assertEqual(four_voter["roster_size"], 4)
        self.assertEqual(four_voter["predictor_names"], {"raw": "G_r09_raw", "temp": "G_r09_temp"})
        for fold in range(5):
            self.assertIn("G_r09_raw", four_voter["folds"][fold])
            self.assertIn("G_r09_temp", four_voter["folds"][fold])
            self.assertNotIn("G_r09_3voter_raw", four_voter["folds"][fold])

        incomplete_candidates = copy.deepcopy(candidates)
        incomplete_graph = incomplete_candidates[0]["provenance_dag"]
        incomplete_graph.nodes = [
            node for node in incomplete_graph.nodes
            if not (node["scope_kind"] == "inner_pair_fit" and node["excluded_folds"] == [0, 1])
        ]
        with self.assertRaises(ValueError):
            track_d.run_g_r09_panel(
                incomplete_candidates, fold_ids,
                outer_labels_by_fold={fold: [label_by_id[row_id] for row_id in fold_ids[fold]] for fold in range(5)},
                official_labels_by_id=label_by_id,
                expected_inner_rows=None,
            )

        source = inspect.getsource(track_d)
        tree = ast.parse(source)
        blocked = {"pick" + "le", "job" + "lib", "un" + "link", "re" + "move", "rm" + "tree"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, blocked)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, blocked)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                self.assertTrue(all(alias.name not in blocked for alias in node.names))


if __name__ == "__main__":
    unittest.main()
