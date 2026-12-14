from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import torch

from whatsllm.experiments.r07 import common as r07_common
from whatsllm.experiments.r07 import track_c_style_and_proto as r07_c2
from whatsllm.experiments.r08 import contracts
from whatsllm.experiments.r08 import nested


def _synthetic_rows(prompts_per_fold: int = 1):
    texts, labels, prompts, sources, pools, folds, ids = [], [], [], [], [], [], []
    for fold in range(5):
        for prompt in range(prompts_per_fold):
            prompt_key = f"official-{fold}-{prompt}"
            for class_index, class_name in enumerate(contracts.LABELS):
                texts.append(
                    f"Author{class_index} fold {fold} prompt {prompt} explains the topic with varied words. "
                    f"Then the writer adds a second sentence, using punctuation, rhythm, and detail {class_index + fold}."
                )
                labels.append(class_name)
                prompts.append(prompt_key)
                sources.append("official")
                pools.append("official")
                folds.append(fold)
                ids.append(f"f{fold}-p{prompt}-c{class_index}")
    return {
        "texts": np.asarray(texts, dtype=object),
        "labels": np.asarray(labels, dtype=object),
        "prompts": np.asarray(prompts, dtype=object),
        "sources": np.asarray(sources, dtype=object),
        "pools": np.asarray(pools, dtype=object),
        "folds": np.asarray(folds, dtype=np.int64),
        "ids": np.asarray(ids, dtype=object),
    }


def _synthetic_features(n_rows: int, seed: int = 11):
    rng = np.random.default_rng(seed)
    return {
        name: rng.normal(size=(n_rows, 4)).astype(np.float32)
        for name in contracts.BACKBONE_ORDER
    }


def _mock_split_fitter(raw, labels, prompt_keys, source_groups, **kwargs):
    train = np.concatenate((
        np.asarray(kwargs["official_train_indices"], dtype=np.int64),
        np.asarray(kwargs["p1_indices"], dtype=np.int64),
        np.asarray(kwargs["p2_indices"], dtype=np.int64),
    ))
    validation = np.asarray(kwargs["validation_indices"], dtype=np.int64)
    features = np.concatenate([np.asarray(raw[name], dtype=np.float64) for name in contracts.BACKBONE_ORDER], axis=1)
    encoded = nested._encode_labels(np.asarray(labels, dtype=object))
    centers = np.zeros((18, features.shape[1]), dtype=np.float64)
    for class_index in range(18):
        selected = train[encoded[train] == class_index]
        if len(selected) == 0:
            raise AssertionError("Synthetic fit lost a class")
        centers[class_index] = features[selected].mean(axis=0)

    def score(indices):
        delta = features[np.asarray(indices, dtype=np.int64), None, :] - centers[None, :, :]
        logits = -np.sum(delta * delta, axis=2)
        return logits, nested._softmax(logits)

    logits, probabilities = score(validation)
    return {
        "logits": logits.astype(np.float32),
        "probabilities": probabilities,
        "validation_indices": validation.copy(),
        "_nested_score_indices": score,
        "_nested_fit_payload": {"centers": centers, "train_indices": np.sort(train)},
    }


def _valid_dag():
    dag = nested.ProvenanceDAG()
    fold_ids = {fold: [f"f{fold}-r{row}" for row in range(18)] for fold in range(5)}
    pair_fits = {}
    for low in range(5):
        for high in range(low + 1, 5):
            excluded = [low, high]
            fit_folds = sorted(set(range(5)) - set(excluded))
            fit_ids = [row_id for fold in fit_folds for row_id in fold_ids[fold]]
            code = nested.exclusion_pair_code(low, high)
            for voter in nested.VOTERS:
                pair_fits[(low, high, voter)] = dag.add_node(
                    voter=voter, scope_kind="inner_pair_fit", excluded_folds=excluded,
                    target_fold=None, fit_ids=fit_ids, fit_prompts=[f"p{fold}" for fold in fit_folds],
                    pred_ids=[], pred_prompts=[], fit_folds=fit_folds, seed=20261207 + code,
                    parent_digests=[], artifact_payload={"pair": [low, high], "voter": voter},
                    metadata={"pair_code": code},
                )
    for outer in range(5):
        for target in range(5):
            if outer == target:
                continue
            low, high = sorted((outer, target))
            code = nested.exclusion_pair_code(outer, target)
            digests = {}
            for voter in nested.VOTERS:
                fit_node = pair_fits[(low, high, voter)]
                fit_folds = sorted(set(range(5)) - {outer, target})
                fit_ids = [row_id for fold in fit_folds for row_id in fold_ids[fold]]
                pred_ids = fold_ids[target]
                prediction = dag.add_node(
                    voter=voter, scope_kind="directed_inner_slice", excluded_folds=[outer, target],
                    target_fold=target, fit_ids=fit_ids, fit_prompts=[f"p{fold}" for fold in fit_folds],
                    pred_ids=pred_ids, pred_prompts=[f"p{target}"], fit_folds=fit_folds,
                    seed=20261207 + code, parent_digests=[fit_node["artifact_sha256"]],
                    artifact_payload={"direction": [outer, target], "voter": voter},
                    metadata={"outer_fold": outer, "pair_code": code},
                )
                digests[voter] = prediction["artifact_sha256"]
            dag.add_directed_slice(
                outer_fold=outer, target_fold=target, ids=fold_ids[target],
                prediction_digests=digests, pair_code=code,
            )
    for outer in range(5):
        fit_folds = sorted(set(range(5)) - {outer})
        fit_ids = [row_id for fold in fit_folds for row_id in fold_ids[fold]]
        parents = [
            node["artifact_sha256"] for node in dag.nodes
            if node["scope_kind"] == "directed_inner_slice"
            and node["metadata"]["outer_fold"] == outer
        ]
        dag.add_node(
            voter="G_meta", scope_kind="calibration_fit", excluded_folds=[outer],
            target_fold=None, fit_ids=fit_ids, fit_prompts=[f"p{fold}" for fold in fit_folds],
            pred_ids=[], pred_prompts=[], fit_folds=fit_folds, seed=20261207,
            parent_digests=parents, artifact_payload={"fold": outer, "u": [1.0, 1.0, 1.0], "beta": 0.0},
            metadata={"outer_fold": outer},
        )
    outer_fit_nodes = {}
    outer_prediction_nodes = {}
    calibration_nodes = {
        node["excluded_folds"][0]: node for node in dag.nodes
        if node["scope_kind"] == "calibration_fit"
    }
    for outer in range(5):
        fit_folds = sorted(set(range(5)) - {outer})
        fit_ids = [row_id for fold in fit_folds for row_id in fold_ids[fold]]
        for voter in nested.VOTERS:
            fit_node = dag.add_node(
                voter=voter, scope_kind="outer_fit", excluded_folds=[outer],
                target_fold=None, fit_ids=fit_ids, fit_prompts=[f"p{fold}" for fold in fit_folds],
                pred_ids=[], pred_prompts=[], fit_folds=fit_folds, seed=20261207 + outer,
                parent_digests=[], artifact_payload={"outer_fit": outer, "voter": voter},
                metadata={"outer_fold": outer},
            )
            pred_node = dag.add_node(
                voter=voter, scope_kind="outer_prediction", excluded_folds=[outer],
                target_fold=outer, fit_ids=fit_ids, fit_prompts=[f"p{fold}" for fold in fit_folds],
                pred_ids=fold_ids[outer], pred_prompts=[f"p{outer}"], fit_folds=fit_folds,
                seed=20261207 + outer, parent_digests=[fit_node["artifact_sha256"]],
                artifact_payload={"outer_prediction": outer, "voter": voter},
                metadata={"outer_fold": outer},
            )
            outer_fit_nodes[(outer, voter)] = fit_node
            outer_prediction_nodes[(outer, voter)] = pred_node
        for rule in nested.POOLING_RULES:
            parents = {outer_prediction_nodes[(outer, voter)]["artifact_sha256"] for voter in nested.VOTERS}
            if rule != "G_equal_raw":
                parents.add(calibration_nodes[outer]["artifact_sha256"])
            dag.add_node(
                voter=rule, scope_kind="pooled_outer_prediction", excluded_folds=[outer],
                target_fold=outer, fit_ids=fit_ids, fit_prompts=[f"p{fold}" for fold in fit_folds],
                pred_ids=fold_ids[outer], pred_prompts=[f"p{outer}"], fit_folds=fit_folds,
                seed=20261207, parent_digests=sorted(parents),
                artifact_payload={"pooled": outer, "rule": rule},
                metadata={"outer_fold": outer},
            )
    return dag, fold_ids


class NestedMathTests(unittest.TestCase):
    def test_canonical_logits_sha256_normalizes_fp32_to_fp64(self):
        values = np.arange(54, dtype=np.float64).reshape(3, 18) / 7.0
        fp32 = values.astype(np.float32)
        fp64 = fp32.astype(np.float64)
        self.assertEqual(
            nested.canonical_logits_sha256(fp32),
            nested.canonical_logits_sha256(fp64),
        )

    def test_pair_codes_and_seed_schedule(self):
        pairs = [(k, j) for k in range(5) for j in range(k + 1, 5)]
        codes = [nested.exclusion_pair_code(k, j) for k, j in pairs]
        self.assertEqual(len(set(codes)), 10)
        for k, j in pairs:
            self.assertEqual(nested.exclusion_pair_code(k, j), nested.exclusion_pair_code(j, k))
        with self.assertRaises(ValueError):
            nested.exclusion_pair_code(2, 2)
        with self.assertRaises(ValueError):
            nested.exclusion_pair_code(-1, 2)
        code = nested.exclusion_pair_code(1, 4)
        schedule = nested.nested_seed_schedule(20261207, code)
        self.assertEqual(schedule["preprocessing"], 20261207 + code)
        self.assertEqual(schedule["neural_head"], 20261207 + 10 * code)
        self.assertEqual(schedule["c2_kmeans_by_class"], [20261207 + 17 * code + c for c in range(18)])

    def test_temperature_bisection_bounds_and_flat_logits(self):
        y = np.tile(np.arange(18, dtype=np.int64), 5)
        base = np.zeros((len(y), 18), dtype=np.float64)
        top = y.copy()
        wrong_rows = np.arange(len(y)) % 10 < 3
        top[wrong_rows] = (top[wrong_rows] + 1) % 18
        base[np.arange(len(y)), top] = 4.0
        overconfident = nested.fit_inverse_temperature(5.0 * base, y)
        underconfident = nested.fit_inverse_temperature(0.15 * base, y)
        self.assertLess(overconfident, 1.0)
        self.assertGreater(underconfident, 1.0)
        self.assertAlmostEqual(nested.fit_inverse_temperature(np.zeros_like(base), y), 1.0)
        wrong = np.zeros_like(base)
        wrong[:, 0] = 10.0
        wrong[:, 1] = -10.0
        self.assertEqual(nested.fit_inverse_temperature(wrong, np.ones(len(y), dtype=np.int64)), 0.2)
        correct = np.full_like(base, -10.0)
        correct[np.arange(len(y)), y] = 10.0
        self.assertEqual(nested.fit_inverse_temperature(correct, y), 4.0)

    def test_beta_zero_identity_weights_and_single_passage_invariance(self):
        rng = np.random.default_rng(17)
        logits = rng.normal(size=(11, 3, 18))
        temperatures = np.asarray([0.7, 1.3, 2.1])
        equal = nested.pool_three_voters(logits, temperatures, 0.0)
        gated_zero, weights = nested.pool_three_voters(logits, temperatures, 0.0, return_weights=True)
        self.assertTrue(np.array_equal(equal, gated_zero))
        np.testing.assert_allclose(weights, 1.0 / 3.0, atol=0.0, rtol=0.0)
        pooled, gates = nested.pool_three_voters(logits, temperatures, 2.0, return_weights=True)
        np.testing.assert_allclose(gates.sum(axis=1), 1.0, atol=1e-15)
        self.assertTrue(np.all(gates >= 1.0 / 6.0 - 1e-15))
        self.assertTrue(np.all(gates <= 2.0 / 3.0 + 1e-15))
        np.testing.assert_allclose(pooled[4], nested.pool_three_voters(logits[4:5], temperatures, 2.0)[0], atol=1e-12)

    def test_beta_grid_ties_choose_smaller_value(self):
        y = np.zeros(4, dtype=np.int64)
        base_correct = 0.5
        tied_correct = base_correct * np.exp(0.000025)

        def controlled_pool_log(_logits, _temperatures, beta):
            correct = tied_correct if beta == 0.05 else base_correct
            probs = np.full((len(y), 18), (1.0 - correct) / 17.0, dtype=np.float64)
            probs[:, 0] = correct
            return np.log(probs), np.full((len(y), 3), 1.0 / 3.0), np.zeros((len(y), 3))

        with mock.patch.object(nested, "_pool_log_components", side_effect=controlled_pool_log):
            beta = nested.fit_reliability_beta(np.zeros((4, 3, 18)), y)
        self.assertEqual(beta, 0.0)


class C2Tests(unittest.TestCase):
    def setUp(self):
        self.rows = _synthetic_rows()
        self.fit_indices = np.flatnonzero(np.isin(self.rows["folds"], [2, 3, 4]))
        self.state = nested.fit_c2_split(
            self.rows["texts"], self.rows["labels"], self.rows["prompts"], self.rows["sources"],
            self.fit_indices, seed=123, code=nested.exclusion_pair_code(0, 1),
            svd_dim=6, row_ids=self.rows["ids"],
        )

    def test_c2_singleton_parity_and_r07_score_formula(self):
        query = "A careful author writes a short sentence. The author then gives another example, clearly."
        batch = [query, self.rows["texts"][0], self.rows["texts"][1]]
        batch_logits = nested.score_c2_passages(self.state, batch)
        singleton_logits = nested.score_c2_passages(self.state, [query])
        np.testing.assert_allclose(singleton_logits[0], batch_logits[0], atol=1e-10, rtol=0.0)

        patches = r07_c2._split_passage_patches(query)
        raw_full = r07_c2._transform_tfidf_svd([query], self.state.raw_svd, is_style_tokens=False)
        style_full = r07_c2._transform_tfidf_svd(
            [r07_common.transform_decontented_style_view(query)], self.state.style_svd, is_style_tokens=True
        )
        dense_full = self.state.stylometry_scaler.transform(r07_common.extract_stylometry_matrix([query])[0])
        dense_full /= np.maximum(np.linalg.norm(dense_full, axis=1, keepdims=True), 1e-8)
        z_full = self.state.multiview_whitener.transform(np.hstack((raw_full, style_full, dense_full)))[0]
        raw_patches = r07_c2._transform_tfidf_svd(patches, self.state.raw_svd, is_style_tokens=False)
        style_patches = r07_c2._transform_tfidf_svd(
            [r07_common.transform_decontented_style_view(p) for p in patches],
            self.state.style_svd, is_style_tokens=True,
        )
        dense_patches = self.state.stylometry_scaler.transform(r07_common.extract_stylometry_matrix(patches)[0])
        dense_patches /= np.maximum(np.linalg.norm(dense_patches, axis=1, keepdims=True), 1e-8)
        z_patches = self.state.multiview_whitener.transform(np.hstack((raw_patches, style_patches, dense_patches)))
        full = np.einsum("d,ckd->ck", z_full, self.state.prototypes).max(axis=1)
        windows = np.einsum("pd,ckd->pck", z_patches, self.state.prototypes).max(axis=2).mean(axis=0)
        expected = (0.5 * full + 0.5 * windows) / 0.08
        np.testing.assert_allclose(batch_logits[0], expected, atol=1e-12, rtol=0.0)

    def test_excluded_text_and_label_mutation_leaves_c2_fit_and_fixed_query_unchanged(self):
        rows = self.rows
        query = "This scoring query remains fixed. It has two independent sentences."
        before = nested.fit_c2_split(
            rows["texts"], rows["labels"], rows["prompts"], rows["sources"], self.fit_indices,
            seed=123, code=nested.exclusion_pair_code(0, 1), svd_dim=6, row_ids=rows["ids"],
        )
        before_digest = nested._hash_value({
            "prototypes": before.prototypes,
            "whitener": before.multiview_whitener.transform_matrix,
            "fit_ids": before.fit_ids,
        })
        before_logits = nested.score_c2_passages(before, [query])
        mutated = {key: value.copy() for key, value in rows.items()}
        excluded = np.flatnonzero(np.isin(mutated["folds"], [0, 1]))
        for index in excluded:
            mutated["texts"][index] = "Changed excluded vocabulary, symbols ### and a different second sentence."
            mutated["labels"][index] = contracts.LABELS[(int(index) + 7) % 18]
        raw_before = _synthetic_features(len(rows["ids"]))
        raw_after = {key: value.copy() for key, value in raw_before.items()}
        for value in raw_after.values():
            value[excluded] += 1000.0
        self.assertTrue(any(not np.array_equal(raw_before[key], raw_after[key]) for key in raw_before))
        after = nested.fit_c2_split(
            mutated["texts"], mutated["labels"], mutated["prompts"], mutated["sources"], self.fit_indices,
            seed=123, code=nested.exclusion_pair_code(0, 1), svd_dim=6, row_ids=mutated["ids"],
        )
        after_digest = nested._hash_value({
            "prototypes": after.prototypes,
            "whitener": after.multiview_whitener.transform_matrix,
            "fit_ids": after.fit_ids,
        })
        self.assertEqual(before_digest, after_digest)
        np.testing.assert_array_equal(before_logits, nested.score_c2_passages(after, [query]))

    def test_row06_and_row12_fixed_query_ancestors_ignore_excluded_mutations(self):
        full = _synthetic_rows(prompts_per_fold=7)
        keep = np.asarray([
            index for index, (fold, prompt) in enumerate(zip(full["folds"], full["prompts"], strict=True))
            if (fold in (0, 1) and prompt.endswith("-0"))
            or fold in (2, 3)
            or (fold == 4 and int(prompt.rsplit("-", 1)[1]) < 6)
        ], dtype=np.int64)
        rows = {key: value[keep].copy() for key, value in full.items()}
        # Twenty complete fit prompts give the frozen 342-d Row 06 PCA enough rows.
        fit_indices = np.flatnonzero(np.isin(rows["folds"], [2, 3, 4]))
        excluded = np.flatnonzero(np.isin(rows["folds"], [0, 1]))
        self.assertEqual(len(fit_indices), 360)
        self.assertEqual(len(excluded), 36)

        query_texts = [
            f"Fixed query author {class_index} writes a first sentence. A second sentence stays unchanged for scoring."
            for class_index in range(18)
        ]
        texts = np.concatenate((rows["texts"], np.asarray(query_texts, dtype=object)))
        labels = np.concatenate((rows["labels"], np.asarray(contracts.LABELS, dtype=object)))
        prompts = np.concatenate((rows["prompts"], np.asarray(["fixed-query"] * 18, dtype=object)))
        sources = np.concatenate((rows["sources"], np.asarray(["official"] * 18, dtype=object)))
        pools = np.concatenate((rows["pools"], np.asarray(["official"] * 18, dtype=object)))
        folds = np.concatenate((rows["folds"], np.full(18, -1, dtype=np.int64)))
        ids = np.concatenate((rows["ids"], np.asarray([f"query-c{c}" for c in range(18)], dtype=object)))
        query_indices = np.arange(len(rows["ids"]), len(ids), dtype=np.int64)
        rng = np.random.default_rng(913)
        raw = {
            name: {
                (depth, pool): rng.normal(size=(len(ids), 40)).astype(np.float32)
                for depth in range(3) for pool in range(3)
            }
            for name in contracts.BACKBONE_ORDER
        }
        pair_code = nested.exclusion_pair_code(0, 1)
        schedule = nested.nested_seed_schedule(20261207, pair_code)
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

        def fit_neural(current_raw, current_labels, voter):
            shared = {
                "official_train_indices": fit_indices,
                "p1_indices": np.empty(0, dtype=np.int64),
                "p2_indices": np.empty(0, dtype=np.int64),
                "validation_indices": query_indices,
                "excluded_fold_indices": excluded,
                "row_pools": pools,
                "prep_seed": schedule["preprocessing"],
                "head_seed": schedule["neural_head"],
                "mask_seed": schedule["neural_head"],
                "epochs": 2,
                "device": "cpu",
            }
            if voter == nested.VOTERS[1]:
                return nested.mixer.fit_predict_mixer_split(
                    current_raw, current_labels, prompts, sources, **shared,
                    backbones=contracts.BACKBONE_ORDER[:3],
                    representation="all_depths_diffs", gate_mode="learned",
                )
            return nested.bounded.fit_predict_bounded_split(
                current_raw, current_labels, prompts, sources, **shared,
                arm="12", backbones=contracts.BACKBONE_ORDER, seed=20261207,
                pair_code=pair_code,
            )

        try:
            before_c2 = nested.fit_c2_split(
                texts, labels, prompts, sources, fit_indices, seed=20261207,
                code=pair_code, svd_dim=6, row_ids=ids,
            )
            before_c2_digest = nested._hash_value(nested._model_payload("C2", {"state": before_c2}))
            before_c2_logits = nested.score_c2_passages(before_c2, query_texts)
            before = {
                voter: fit_neural(raw, labels, voter)
                for voter in (nested.VOTERS[1], nested.VOTERS[2])
            }

            mutated_raw = {
                name: {key: value.copy() for key, value in blocks.items()}
                for name, blocks in raw.items()
            }
            mutated_texts, mutated_labels = texts.copy(), labels.copy()
            for blocks in mutated_raw.values():
                for values in blocks.values():
                    values[excluded] += 500.0
            mutated_texts[excluded] = "Mutated excluded prompt vocabulary and sentence form."
            for index in excluded:
                mutated_labels[index] = contracts.LABELS[(int(index) + 5) % 18]

            after_c2 = nested.fit_c2_split(
                mutated_texts, mutated_labels, prompts, sources, fit_indices,
                seed=20261207, code=pair_code, svd_dim=6, row_ids=ids,
            )
            self.assertEqual(before_c2_digest, nested._hash_value(nested._model_payload("C2", {"state": after_c2})))
            np.testing.assert_array_equal(before_c2_logits, nested.score_c2_passages(after_c2, query_texts))
            for voter in (nested.VOTERS[1], nested.VOTERS[2]):
                after = fit_neural(mutated_raw, mutated_labels, voter)
                self.assertEqual(
                    nested._hash_value(nested._model_payload(voter, before[voter])),
                    nested._hash_value(nested._model_payload(voter, after)),
                )
                self.assertLessEqual(
                    float(np.max(np.abs(before[voter]["logits"] - after["logits"]))), 1e-6
                )
        finally:
            torch.set_num_threads(old_threads)


class ProvenanceTests(unittest.TestCase):
    def test_valid_dag_covers_all_directed_slices(self):
        dag, fold_ids = _valid_dag()
        self.assertTrue(nested.verify_nested_provenance_dag(dag, fold_ids))
        self.assertEqual(len(dag.directed_slices), 20)

    def test_dag_rejects_global_contaminated_dangling_and_bad_ids(self):
        dag, fold_ids = _valid_dag()
        bad = copy.deepcopy(dag)
        pair_fit = next(
            n for n in bad.nodes
            if n["scope_kind"] == "inner_pair_fit" and n["excluded_folds"] == [0, 1] and n["voter"] == "C2"
        )
        global_oof = bad.add_node(
            voter="legacy_global", scope_kind="global_oof", excluded_folds=[0],
            target_fold=None, fit_ids=fold_ids[1] + fold_ids[2] + fold_ids[3] + fold_ids[4],
            fit_prompts=["global"], pred_ids=fold_ids[0], pred_prompts=["p0"],
            fit_folds=[1, 2, 3, 4], seed=7, parent_digests=[],
            artifact_payload={"role": "global OOF"},
        )
        pair_fit["parent_digests"] = [global_oof["artifact_sha256"]]
        with self.assertRaises(ValueError):
            nested.verify_nested_provenance_dag(bad, fold_ids)

        bad = copy.deepcopy(dag)
        pair_fit = next(
            n for n in bad.nodes
            if n["scope_kind"] == "inner_pair_fit" and n["excluded_folds"] == [0, 1] and n["voter"] == "C2"
        )
        # This valid calibration artifact is two edges upstream of the
        # directed prediction. Its outer-2 fit includes folds 0 and 1.
        contaminated_fit = next(
            n for n in bad.nodes
            if n["scope_kind"] == "calibration_fit" and n["excluded_folds"] == [2]
        )
        pair_fit["parent_digests"] = [contaminated_fit["artifact_sha256"]]
        with self.assertRaises(ValueError):
            nested.verify_nested_provenance_dag(bad, fold_ids)

        bad = copy.deepcopy(dag)
        pair_fit = next(
            n for n in bad.nodes
            if n["scope_kind"] == "inner_pair_fit" and n["excluded_folds"] == [0, 1] and n["voter"] == "C2"
        )
        outer_only = next(
            n for n in bad.nodes
            if n["scope_kind"] == "outer_prediction" and n["excluded_folds"] == [2] and n["voter"] == "C2"
        )
        pair_fit["parent_digests"] = [outer_only["artifact_sha256"]]
        with self.assertRaises(ValueError):
            nested.verify_nested_provenance_dag(bad, fold_ids)

        bad = copy.deepcopy(dag)
        node = next(n for n in bad.nodes if n["scope_kind"] == "directed_inner_slice")
        node["parent_digests"] = ["0" * 64]
        with self.assertRaises(ValueError):
            nested.verify_nested_provenance_dag(bad, fold_ids)

        bad = copy.deepcopy(dag)
        bad.directed_slices[0]["ids"].append(bad.directed_slices[0]["ids"][0])
        with self.assertRaises(ValueError):
            nested.verify_nested_provenance_dag(bad, fold_ids)

        bad = copy.deepcopy(dag)
        calibration = next(n for n in bad.nodes if n["scope_kind"] == "calibration_fit")
        calibration["fit_ids"].pop()
        calibration["fit_ids_sha256"] = nested._hash_ids(calibration["fit_ids"])
        with self.assertRaises(ValueError):
            nested.verify_nested_provenance_dag(bad, fold_ids)

    def test_dag_rejects_authoritative_excluded_id_hidden_by_fit_folds(self):
        dag, fold_ids = _valid_dag()
        bad = copy.deepcopy(dag)
        pair_fit = next(
            node for node in bad.nodes
            if node["scope_kind"] == "inner_pair_fit"
            and node["excluded_folds"] == [0, 1]
            and node["voter"] == "C2"
        )
        pair_fit["fit_ids"] = sorted(pair_fit["fit_ids"] + [fold_ids[0][0]])
        pair_fit["fit_ids_sha256"] = nested._hash_ids(pair_fit["fit_ids"])
        self.assertEqual(pair_fit["fit_folds"], [2, 3, 4])
        with self.assertRaisesRegex(ValueError, "excluded Official IDs"):
            nested.verify_nested_provenance_dag(bad, fold_ids)


class NestedRunnerTests(unittest.TestCase):
    def test_fit_hooks_abort_before_third_inner_fit_starts(self):
        rows = _synthetic_rows(prompts_per_fold=1)
        features = _synthetic_features(len(rows["ids"]))
        fit_starts = []
        monitor_forwards = {}
        monitor_checks = []
        stop_checks = []

        class Monitor:
            def check(self, *, force=False):
                monitor_checks.append(force)

        def stop_check():
            stop_checks.append(len(stop_checks) + 1)
            return len(stop_checks) == 3

        original_c2_fitter = nested.fit_predict_c2_split

        def record_c2(*args, **kwargs):
            fit_starts.append("C2")
            return original_c2_fitter(*args, **kwargs)

        def record_row06(*args, **kwargs):
            fit_starts.append(nested.VOTERS[1])
            monitor_forwards["row06"] = (kwargs.get("contention_monitor"), kwargs.get("stop_check"))
            return _mock_split_fitter(*args, **kwargs)

        def record_row12(*args, **kwargs):
            fit_starts.append(nested.VOTERS[2])
            return _mock_split_fitter(*args, **kwargs)

        monitor = Monitor()
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.object(nested, "fit_predict_c2_split", side_effect=record_c2), \
                 mock.patch.object(nested.mixer, "fit_predict_mixer_split", side_effect=record_row06), \
                 mock.patch.object(nested.bounded, "fit_predict_bounded_split", side_effect=record_row12):
                with self.assertRaisesRegex(InterruptedError, "stop_check"):
                    nested.run_track_g_nested(
                        features, rows["texts"], rows["labels"], rows["prompts"], rows["sources"],
                        rows["pools"], rows["folds"], rows["ids"], seed=19, svd_dim=6,
                        epochs=2, output_dir="runs/NTL-R08/stop_before_third",
                        project_root=temporary, contention_monitor=monitor, stop_check=stop_check,
                    )
        self.assertEqual(fit_starts, ["C2", nested.VOTERS[1]])
        self.assertEqual(monitor_checks, [True, True, True])
        self.assertEqual(stop_checks, [1, 2, 3])
        self.assertEqual(monitor_forwards["row06"], (monitor, stop_check))

    def test_fast_synthetic_nested_run_writes_three_oofs_and_verified_dag(self):
        rows = _synthetic_rows(prompts_per_fold=1)
        dev_prompt_keys = np.asarray([f"dev::{value}" for value in rows["prompts"]], dtype=object)
        features = _synthetic_features(len(rows["ids"]))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with mock.patch.object(nested.mixer, "fit_predict_mixer_split", side_effect=_mock_split_fitter), \
                 mock.patch.object(nested.bounded, "fit_predict_bounded_split", side_effect=_mock_split_fitter):
                result = nested.run_track_g_nested(
                    features, rows["texts"], rows["labels"], dev_prompt_keys, rows["sources"],
                    rows["pools"], rows["folds"], rows["ids"], seed=41, svd_dim=6,
                    epochs=2, output_dir="runs/NTL-R08/G", project_root=root,
                )
            self.assertEqual(set(result["oof"]), set(nested.POOLING_RULES))
            self.assertEqual(result["fit_counts"]["symmetric_pairs_per_voter"], {v: 10 for v in nested.VOTERS})
            self.assertEqual(result["fit_counts"]["outer_fits_per_voter"], {v: 5 for v in nested.VOTERS})
            for outer in range(5):
                self.assertEqual(result["inner_logits"][outer].shape, (72, 3, 18))
                self.assertEqual(result["inner_probabilities"][outer].shape, (72, 3, 18))
                self.assertEqual(result["calibration"][outer]["inner_rows"], 72)
            for rule in nested.POOLING_RULES:
                frame = result["oof"][rule]
                self.assertEqual(len(frame), 90)
                self.assertIn("prompt_id", frame.columns)
                self.assertEqual(
                    frame["prompt_id"].tolist(),
                    [str(value).removeprefix("dev::") for value in frame["prompt_key"]],
                )
                probs = frame[[f"prob_{c:02d}" for c in range(18)]].to_numpy()
                np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)
                self.assertTrue(Path(result["oof_paths"][rule]).is_file())
                parquet_frame = pd.read_parquet(result["oof_paths"][rule])
                self.assertIn("prompt_id", parquet_frame.columns)
                self.assertEqual(
                    parquet_frame["prompt_id"].tolist(),
                    [str(value).removeprefix("dev::") for value in parquet_frame["prompt_key"]],
                )
            self.assertTrue(Path(result["provenance_dag_path"]).is_file())
            self.assertTrue(Path(result["calibration_summary_path"]).is_file())
            self.assertTrue(nested.verify_nested_provenance_dag(
                result["provenance_dag"], {k: rows["ids"][rows["folds"] == k].tolist() for k in range(5)}
            ))
            forbidden_suffixes = {".pkl", ".pickle", ".joblib"}
            self.assertFalse(any(path.suffix in forbidden_suffixes for path in root.rglob("*") if path.is_file()))
            self.assertEqual(len([n for n in result["provenance_dag"].nodes if n["scope_kind"] == "inner_pair_fit"]), 30)
            seed_nodes = [n for n in result["provenance_dag"].nodes if n["scope_kind"] == "inner_pair_fit"]
            for node in seed_nodes:
                code = node["metadata"]["pair_code"]
                self.assertEqual(node["metadata"]["seed_schedule"]["preprocessing"], 41 + code)
                self.assertEqual(node["metadata"]["seed_schedule"]["neural_head"], 41 + 10 * code)

            fp32_reuse_artifacts = copy.deepcopy(result["outer_fit_artifacts"])
            for voter_map in fp32_reuse_artifacts.values():
                for voter in (nested.VOTERS[1], nested.VOTERS[2]):
                    voter_map[voter]["logits"] = voter_map[voter]["logits"].astype(np.float32)
                    voter_map[voter]["result"]["logits"] = voter_map[voter]["result"]["logits"].astype(np.float32)
            with mock.patch.object(nested.mixer, "fit_predict_mixer_split", side_effect=_mock_split_fitter) as row06_fit, \
                 mock.patch.object(nested.bounded, "fit_predict_bounded_split", side_effect=_mock_split_fitter) as row12_fit:
                reused = nested.run_track_g_nested(
                    features, rows["texts"], rows["labels"], dev_prompt_keys, rows["sources"],
                    rows["pools"], rows["folds"], rows["ids"], seed=41, svd_dim=6,
                    epochs=2, output_dir="runs/NTL-R08/G_reuse", project_root=root,
                    reuse_outer_fits=fp32_reuse_artifacts, prompt_ids=rows["prompts"],
                )
            self.assertEqual(reused["fit_counts"]["outer_fits_reused"][nested.VOTERS[1]], 5)
            self.assertEqual(reused["fit_counts"]["outer_fits_reused"][nested.VOTERS[2]], 5)
            self.assertEqual(reused["fit_counts"]["outer_fits_run"]["C2"], 5)
            self.assertEqual(reused["fit_counts"]["outer_fits_run"][nested.VOTERS[1]], 0)
            self.assertEqual(reused["fit_counts"]["outer_fits_run"][nested.VOTERS[2]], 0)
            self.assertEqual(row06_fit.call_count, 10)
            self.assertEqual(row12_fit.call_count, 10)


if __name__ == "__main__":
    unittest.main()
