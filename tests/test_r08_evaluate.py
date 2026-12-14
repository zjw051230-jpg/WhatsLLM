from __future__ import annotations

import ast
import io
import json
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r08 import bounded, contracts, evaluate, factorial, mixer, nested, run


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _frozen_registry():
    return contracts.load_frozen_registry(project_root=ROOT)


def _reference(n_prompts: int = 5) -> pd.DataFrame:
    labels = np.tile(np.arange(18, dtype=np.int64), n_prompts)
    prompt_index = np.repeat(np.arange(n_prompts), 18)
    return pd.DataFrame(
        {
            "id": [f"id-{prompt:02d}-{klass:02d}" for prompt in range(n_prompts) for klass in range(18)],
            "prompt_id": [f"prompt-{prompt:02d}" for prompt in prompt_index],
            "fold": prompt_index.astype(np.int64) % 5,
            "y_true": [contracts.LABELS[int(value)] for value in labels],
        }
    )


def _probabilities(reference: pd.DataFrame, *, correct_mass: float = 0.8) -> np.ndarray:
    labels = np.asarray([contracts.LABEL_TO_IDX[value] for value in reference["y_true"]], dtype=np.int64)
    values = np.full((len(reference), 18), (1.0 - correct_mass) / 17.0, dtype=np.float64)
    values[np.arange(len(reference)), labels] = correct_mass
    return values


def _oof(reference: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    table = reference.copy()
    for index in range(18):
        table[f"prob_{index}"] = probabilities[:, index]
    return table


class R08EvaluateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.registry = _frozen_registry()

    def test_canonicalization_preserves_exact_fp64_floor_and_row_sum(self):
        probabilities = np.zeros((3, 18), dtype=np.float32)
        probabilities[:, 0] = 1.0
        canonical = evaluate.canonicalize_probability_matrix(probabilities)
        self.assertEqual(canonical.dtype, np.float64)
        self.assertTrue(np.all(canonical >= 1e-12))
        np.testing.assert_array_equal(canonical.sum(axis=1), np.ones(3, dtype=np.float64))

    def test_per_fit_timer_resets_after_each_eleven_minute_base_fit(self):
        timer = run._PerFitTimer()
        limit_seconds = 20.0 * 60.0
        first_started = 0.0
        timer.begin(first_started)
        self.assertEqual(timer.elapsed(first_started + 11.0 * 60.0), 11.0 * 60.0)
        self.assertLess(timer.finish(first_started + 11.0 * 60.0), limit_seconds)

        second_started = first_started + 11.0 * 60.0
        timer.begin(second_started)
        self.assertEqual(timer.elapsed(second_started + 11.0 * 60.0), 11.0 * 60.0)
        self.assertLess(timer.finish(second_started + 11.0 * 60.0), limit_seconds)
        self.assertGreater(22.0 * 60.0, limit_seconds)

    def test_self_comparison_is_literal_zero_and_distinct_small_delta_is_not_snapped(self):
        reference = _reference()
        p_a = _probabilities(reference, correct_mass=0.8)
        p_b = p_a.copy()
        y = np.asarray([contracts.LABEL_TO_IDX[value] for value in reference["y_true"]])
        # A 1e-9 movement keeps every argmax fixed but changes true-class NLL.
        p_b[np.arange(len(y)), y] -= 1e-9
        other = (np.arange(len(y)) + 1) % 18
        p_b[np.arange(len(y)), other] += 1e-9
        stats_a = evaluate.compute_predictor_stats(reference, p_a, name="same", config_id="same")
        self_stats = evaluate.compare_predictors_bootstrap("same", stats_a, "same", stats_a)
        for key in ("delta_ba", "delta_hits", "delta_ll", "ci_low", "ci_high", "frac_pos", "frac_neg"):
            self.assertEqual(self_stats[key], 0.0, key)

        stats_b = evaluate.compute_predictor_stats(reference, p_b, name="perturbed", config_id="different")
        draws = evaluate.fixed_prompt_bootstrap_draws(5, num_draws=137)
        result = evaluate.compare_predictors_bootstrap("same", stats_a, "perturbed", stats_b, draws=draws)
        self.assertEqual(result["delta_hits"], 0.0)
        self.assertEqual(result["delta_ba"], 0.0)
        self.assertEqual(result["delta_hits"], float(stats_a.hits - stats_b.hits))
        self.assertNotEqual(result["delta_ll"], 0.0)

        # Independent FP64 prompt-level recomputation and fixed draw fractions.
        ca = evaluate.canonicalize_probability_matrix(p_a)
        cb = evaluate.canonicalize_probability_matrix(p_b)
        prompt_ids = sorted(reference["prompt_id"].astype(str).unique())
        ll_a, ll_b, hits_a, hits_b = [], [], [], []
        for prompt in prompt_ids:
            rows = np.flatnonzero(reference["prompt_id"].astype(str).to_numpy() == prompt)
            labels = y[rows]
            ll_a.append(float(-np.log(ca[rows, labels]).mean(dtype=np.float64)))
            ll_b.append(float(-np.log(cb[rows, labels]).mean(dtype=np.float64)))
            hits_a.append(int(np.count_nonzero(ca[rows].argmax(axis=1) == labels)))
            hits_b.append(int(np.count_nonzero(cb[rows].argmax(axis=1) == labels)))
        d_ll = np.asarray(ll_a) - np.asarray(ll_b)
        expected_ll = float(d_ll.mean(dtype=np.float64))
        draw_ll = d_ll[draws].mean(axis=1, dtype=np.float64)
        self.assertEqual(result["delta_ll"], expected_ll)
        self.assertEqual(result["frac_ll_neg"], float(np.mean(draw_ll < 0.0)))
        d_hits = np.asarray(hits_a) - np.asarray(hits_b)
        draw_hits = d_hits[draws].mean(axis=1, dtype=np.float64)
        self.assertEqual(result["frac_pos"], float(np.mean(draw_hits > 0.0)))
        self.assertEqual(result["frac_neg"], float(np.mean(draw_hits < 0.0)))

        p_c = p_a.copy()
        p_c[0, :] = 0.001 / 17.0
        p_c[0, 1] = 0.999
        stats_c = evaluate.compute_predictor_stats(reference, p_c, name="one_miss", config_id="different")
        one_hit = evaluate.compare_predictors_bootstrap("same", stats_a, "one_miss", stats_c, draws=draws)
        self.assertEqual(one_hit["delta_hits"], 1.0)

        stats_a.metadata["backend"] = "gpu"
        stats_b.metadata["backend"] = "cpu"
        mixed = evaluate.compare_predictors_bootstrap("same", stats_a, "perturbed", stats_b, draws=draws)
        self.assertEqual(mixed["status"], "BACKEND_MIXED")
        self.assertTrue(mixed["backend_mixed"])

        # Distinct cached objects with identical display names are not a
        # self-comparison, even when callers reuse the same comparison labels.
        same_name_a = evaluate.compute_predictor_stats(reference, p_a, name="duplicate", config_id="a")
        same_name_b = evaluate.compute_predictor_stats(reference, p_b, name="duplicate", config_id="b")
        same_label = evaluate.compare_predictors_bootstrap(
            "duplicate", same_name_a, "duplicate", same_name_b, draws=draws,
        )
        self.assertNotEqual(same_label["delta_ll"], 0.0)

    def test_runner_reads_device_selection_as_a_dict_for_gpu_and_cpu(self):
        gpu_selection = {
            "device": "cuda:0", "physical_gpu": 4, "cpu_threads": 4,
            "threadpool_limit_state": {"threadpool_limits_applied": True},
        }
        with mock.patch.object(contracts, "select_authorized_device", return_value=gpu_selection) as select:
            profile = run._select_device_profile(preferred_gpu=4, cpu_threads=16)
        self.assertEqual(profile[:4], ("cuda:0", "cuda:4", 4, 4))
        select.assert_called_once_with(preferred_gpu=4, fallback_cpu_threads=16, allow_cuda=True)

        cpu_selection = {
            "device": "cpu", "physical_gpu": None, "cpu_threads": 16,
            "threadpool_limit_state": {"threadpool_limits_applied": True},
        }
        with mock.patch.object(contracts, "select_authorized_device", return_value=cpu_selection) as select:
            profile = run._select_device_profile(preferred_gpu=4, cpu_threads=16, force_cpu=True)
        self.assertEqual(profile[:4], ("cpu", "cpu", None, 16))
        select.assert_called_once_with(preferred_gpu=4, fallback_cpu_threads=16, allow_cuda=False)

    def test_fresh_oof_leaf_uses_contract_writers_and_canonical_prompt_id(self):
        reference = _reference()
        row_index = reference.rename(columns={"y_true": "model"}).copy()
        row_index["prompt_key"] = "dev::" + row_index["prompt_id"]
        row_index["source_group"] = "official"
        frame = run._oof_frame(
            row_index, _probabilities(reference), np.arange(len(reference)), fold=0, seed=20261207,
        )
        self.assertEqual(frame["prompt_id"].iloc[0], reference["prompt_id"].iloc[0])
        self.assertFalse(frame["prompt_id"].str.startswith("dev::").any())
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            runs_dir = root / "runs/NTL-R08"
            runs_dir.mkdir(parents=True)
            bindings = run._resume_bindings(cache_digests={"row_index.parquet": "cache-digest"}, registry_sha="registry-digest")
            saved = run._save_oof_fold(
                root, runs_dir, "r08_05_f1_l100_uniform", frame,
                attempt=0, seed=20261207, fold=0, backend="cpu",
                bindings=bindings, epochs=45, svd_dim=320,
            )
            self.assertTrue(saved.is_file())
            loaded = run._load_verified_oof_fold(
                root, runs_dir, "r08_05_f1_l100_uniform", attempt=0,
                seed=20261207, fold=0, bindings=bindings, expected_backend="cpu",
                epochs=45, svd_dim=320,
            )
            self.assertIsInstance(loaded, pd.DataFrame)
            self.assertEqual(loaded["prompt_id"].tolist(), frame["prompt_id"].tolist())
            self.assertIsNone(run._load_verified_oof_fold(
                root, runs_dir, "r08_05_f1_l100_uniform", attempt=0,
                seed=20261207, fold=0, bindings=bindings, expected_backend="cuda:4",
                epochs=45, svd_dim=320,
            ))
            self.assertIsNone(run._load_verified_oof_fold(
                root, runs_dir, "r08_05_f1_l100_uniform", attempt=0,
                seed=20261207, fold=0, bindings=bindings, expected_backend="cpu",
                epochs=45, svd_dim=8,
            ))
            changed_registry = {**bindings, "registry_sha256": "changed-registry"}
            self.assertIsNone(run._load_verified_oof_fold(
                root, runs_dir, "r08_05_f1_l100_uniform", attempt=0,
                seed=20261207, fold=0, bindings=changed_registry, expected_backend="cpu",
                epochs=45, svd_dim=320,
            ))
            for key, changed in (
                ("cache_audit_sha256", "changed-cache-audit"),
                ("cache_digests", {"row_index.parquet": "changed-cache"}),
                ("split_sha256", "changed-split"),
            ):
                mismatched = {**bindings, key: changed}
                self.assertIsNone(run._load_verified_oof_fold(
                    root, runs_dir, "r08_05_f1_l100_uniform", attempt=0,
                    seed=20261207, fold=0, bindings=mismatched, expected_backend="cpu",
                    epochs=45, svd_dim=320,
                ))

    def test_f0_backend_mixing_is_incomplete_and_overlay_inherits_backend(self):
        reference = _reference()
        probabilities = _probabilities(reference)
        stats = {}
        for seed in evaluate._F0_SEEDS:
            for config_id in run._F0_IDS:
                name = f"{config_id}@seed-{seed}"
                stats[name] = evaluate.compute_predictor_stats(reference, probabilities, name=name)
                stats[name].metadata["backend"] = "cpu"
        mixed_left = f"{run._F0_IDS[2]}@seed-{evaluate._F0_SEEDS[0]}"
        mixed_right = f"{run._F0_IDS[0]}@seed-{evaluate._F0_SEEDS[0]}"
        stats[mixed_left].metadata["backend"] = "cuda:4"
        contrasts = {}
        for seed in evaluate._F0_SEEDS:
            suffix = f"@seed-{seed}"
            for left, right in (
                (run._F0_IDS[2], run._F0_IDS[0]),
                (run._F0_IDS[3], run._F0_IDS[1]),
                (run._F0_IDS[1], run._F0_IDS[0]),
                (run._F0_IDS[3], run._F0_IDS[2]),
            ):
                key = (left + suffix, right + suffix)
                contrasts[key] = evaluate._comparison_if_ready(*key, stats, evaluate.fixed_prompt_bootstrap_draws(5, num_draws=30))
        f0 = evaluate._f0_contrasts(stats, contrasts)
        self.assertEqual(f0["by_seed"][str(evaluate._F0_SEEDS[0])]["Z_minus_X"]["CE"]["status"], "INCOMPLETE")
        self.assertEqual(f0["by_seed"][str(evaluate._F0_SEEDS[0])]["difference_in_differences"]["status"], "INCOMPLETE")
        self.assertEqual(f0["mean_contrast_no_seed_ensemble"]["status"], "INCOMPLETE")

        base = _oof(reference, probabilities)
        base.attrs["backend"] = "cpu"
        base.attrs["backend_by_fold"] = {str(fold): "cpu" for fold in range(5)}
        archived = _oof(reference, probabilities)
        archived.attrs["backend"] = "cuda:4"
        archived.attrs["backend_by_fold"] = {str(fold): "cuda:4" for fold in range(5)}
        result = evaluate.evaluate_r08_run(
            {"r08_06_f1_f2_no14b_learned": base, "ref_C9": archived},
            project_root=ROOT, registry=self.registry, reference=reference,
            expected_n=len(reference), b8_voter_probs=[probabilities] * 8,
        )
        overlay = result["stats"]["r08_06_f1_f2_no14b_learned__B8_overlay"]
        self.assertEqual(overlay.metadata.get("backend"), "cpu")
        overlay_vs_archived = next(
            item for item in result["comparisons"]
            if item.get("name_a") == "r08_06_f1_f2_no14b_learned__B8_overlay"
            and item.get("name_b") == "ref_C9"
        )
        self.assertEqual(overlay_vs_archived["status"], "COMPLETE")
        self.assertFalse(overlay_vs_archived["backend_mixed"])

    def test_archived_refs_are_backend_eligible_and_canonicalized_once(self):
        n_prompts = 50
        labels = np.tile(np.arange(18, dtype=np.int64), n_prompts)
        prompt_index = np.repeat(np.arange(n_prompts), 18)
        reference = pd.DataFrame({
            "id": [f"archive-{prompt:02d}-{klass:02d}" for prompt in range(n_prompts) for klass in range(18)],
            "prompt_id": [f"archive-prompt-{prompt:02d}" for prompt in prompt_index],
            "fold": np.repeat(np.arange(5), 180),
            "y_true": [contracts.LABELS[int(value)] for value in labels],
        })

        def matrix_with_hits(hits: int, *, correct_mass: float = 0.8, wrong_mass: float = 0.05) -> np.ndarray:
            matrix = np.empty((900, 18), dtype=np.float64)
            for row, truth in enumerate(labels):
                truth = int(truth)
                if row < hits:
                    matrix[row] = (1.0 - correct_mass) / 17.0
                    matrix[row, truth] = correct_mass
                else:
                    prediction = (truth + 1) % 18
                    matrix[row] = wrong_mass / 16.0
                    matrix[row, truth] = wrong_mass
                    matrix[row, prediction] = 1.0 - 2.0 * wrong_mass
            return matrix

        archived_7g = matrix_with_hits(371)
        archived_b8 = matrix_with_hits(384)
        ll_target = 1.6987145069241831
        wrong_mass = float(np.exp((-900.0 * ll_target - 406.0 * np.log(0.8)) / 494.0))
        archived_c9 = matrix_with_hits(406, wrong_mass=wrong_mass)
        archived_a2 = archived_c9 ** 0.9
        archived_a2 /= archived_a2.sum(axis=1, keepdims=True)
        voter_logits = (9.0 * np.log(archived_c9) - np.log(archived_a2)) / 8.0
        voter_logits -= voter_logits.max(axis=1, keepdims=True)
        voter = np.exp(voter_logits)
        voter /= voter.sum(axis=1, keepdims=True)
        voters = [voter.copy() for _ in range(8)]
        archived = {"7g": archived_7g, "B8": archived_b8, "C9": archived_c9}
        replay = {
            "status": "ARCHIVED_REPLAY_VERIFIED", "dev": reference,
            "probabilities": {**archived, "A2": archived_a2},
            "b8_voters": voters, "parity": {"status": "ARCHIVED_REPLAY_VERIFIED"},
        }

        candidate = _probabilities(reference, correct_mass=0.73)

        def fitted(probabilities: np.ndarray, backend: str) -> pd.DataFrame:
            frame = _oof(reference, probabilities)
            frame.attrs["backend"] = backend
            frame.attrs["backend_by_fold"] = {str(fold): backend for fold in range(5)}
            return frame

        predictors = {
            "r08_06_f1_f2_no14b_learned": fitted(candidate, "cuda:4"),
            "r08_09_f2_learned": fitted(candidate, "cuda:4"),
            "r08_08_f2_uniform_n_raw": fitted(candidate, "cpu"),
        }
        original_canonicalize = evaluate.canonicalize_probability_matrix
        canonicalized = {key: 0 for key in archived}

        def canonicalize_spy(probabilities, **kwargs):
            matrix = np.asarray(probabilities)
            for key, target in archived.items():
                if matrix.shape == target.shape and np.array_equal(matrix, target):
                    canonicalized[key] += 1
            return original_canonicalize(probabilities, **kwargs)

        with mock.patch.object(evaluate, "canonicalize_probability_matrix", side_effect=canonicalize_spy):
            result = evaluate.evaluate_r08_run(
                predictors, project_root=ROOT, registry=self.registry,
                reference=reference, expected_n=900, archived_replay=replay,
                b8_voter_probs=voters,
            )
        self.assertEqual(canonicalized, {"7g": 1, "B8": 1, "C9": 1})
        self.assertEqual(result["stats"]["ref_C9"].metadata["backend_profile"], "ARCHIVED_R07_FROZEN")
        pairs = {(item["name_a"], item["name_b"]): item for item in result["comparisons"]}
        archived_comparison = pairs[("r08_06_f1_f2_no14b_learned__B8_overlay", "ref_C9")]
        self.assertEqual(archived_comparison["status"], "COMPLETE")
        self.assertFalse(archived_comparison["backend_mixed"])
        self.assertEqual(
            pairs[("r08_09_f2_learned", "r08_08_f2_uniform_n_raw")]["status"],
            "BACKEND_MIXED",
        )
    def test_source_has_no_file_delete_calls(self):
        for module in (evaluate, run):
            tree = ast.parse(pathlib.Path(module.__file__).read_text(encoding="utf-8"))
            delete_calls = []
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
                if name in {"unlink", "remove", "rmtree"}:
                    delete_calls.append((name, node.lineno))
            self.assertEqual(delete_calls, [], f"{module.__name__} has deletion calls: {delete_calls}")

    def test_mocked_production_wiring_resume_and_standalone_eval(self):
        registry, registry_sha = self.registry
        labels = np.tile(np.arange(18, dtype=np.int64), 50)
        prompt_index = np.repeat(np.arange(50), 18)
        dev = pd.DataFrame({
            "id": [f"wire-dev-{p:02d}-{c:02d}" for p in range(50) for c in range(18)],
            "prompt_id": [f"wire-dev-prompt-{p:02d}" for p in prompt_index],
            "fold": np.repeat(np.arange(5), 180),
            "model": [contracts.LABELS[value] for value in labels],
            "text": [f"synthetic dev fixture {index}" for index in range(900)],
        })
        dev["y_true"] = dev["model"]

        def pool_frame(name: str, n_rows: int) -> pd.DataFrame:
            row_labels = np.arange(n_rows, dtype=np.int64) % 18
            prompt_numbers = np.arange(n_rows, dtype=np.int64) // 18
            return pd.DataFrame({
                "id": [f"wire-{name}-{index:04d}" for index in range(n_rows)],
                "prompt_id": [f"wire-{name}-prompt-{number:04d}" for number in prompt_numbers],
                "fold": np.full(n_rows, -1, dtype=np.int64),
                "model": [contracts.LABELS[value] for value in row_labels],
                "text": [f"synthetic {name} fixture {index}" for index in range(n_rows)],
            })

        p1 = pool_frame("p1", 2466)
        p2 = pool_frame("p2", 767)
        dev["source_group"] = "official"
        p1["source_group"] = "p1"
        p2["source_group"] = "p2"
        raw_row_index = pd.concat((dev, p1, p2), ignore_index=True)[["id", "prompt_id", "model", "source_group"]].copy()
        raw_row_index["prompt_key"] = raw_row_index["source_group"] + "::" + raw_row_index["prompt_id"]
        raw_row_index = raw_row_index[["id", "prompt_key", "model", "source_group"]]
        enriched_row_index = raw_row_index.copy()
        enriched_row_index["prompt_id"] = enriched_row_index["prompt_key"].str.split("::", n=1).str[1]
        enriched_row_index["fold"] = np.concatenate((dev["fold"].to_numpy(), np.full(2466 + 767, -1, dtype=np.int64)))
        enriched_row_index["row_pool"] = np.concatenate((np.full(900, "official_dev"), np.full(2466, "P1"), np.full(767, "P2")))
        arrays = {name: np.zeros((4133, 1), dtype=np.float32) for name in contracts.BACKBONE_ORDER}
        cache_digests = {"row_index.parquet": "a" * 64, **{f"{name}.npy": f"{index + 1:x}" * 64 for index, name in enumerate(contracts.BACKBONE_ORDER)}}
        datasets = {"dev": dev, "p1": p1, "p2": p2}
        counters = {"f0": 0, "mixer": 0, "n": 0, "nested": 0}

        def probabilities_for(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            y = np.asarray([
                contracts.LABEL_TO_IDX[str(value)]
                for value in enriched_row_index.iloc[np.asarray(indices, dtype=np.int64)]["model"]
            ], dtype=np.int64)
            logits = np.full((len(y), 18), -2.0, dtype=np.float32)
            logits[np.arange(len(y)), y] = 2.0
            stable = logits.astype(np.float64)
            stable -= stable.max(axis=1, keepdims=True)
            probs = np.exp(stable)
            probs /= probs.sum(axis=1, keepdims=True)
            return logits, probs

        def fake_f0(*args, seeds, **kwargs):
            counters["f0"] += 1
            source_dev = args[0].copy()
            source_dev["prompt_id"] = source_dev["prompt_id"].astype(str)
            cells = {}
            for config_id in run._F0_IDS:
                seed_results = {}
                for seed in seeds:
                    frame = _oof(source_dev, _probabilities(source_dev))
                    frame["seed"] = int(seed)
                    seed_results[int(seed)] = {"oof": frame}
                cells[config_id] = {"seed_results": seed_results}
            return {"cells": cells, "elapsed_seconds": 0.0}

        def fake_mixer(raw, labels_arg, prompt_keys, source_groups, *, validation_indices, backbones, gate_mode, **kwargs):
            counters["mixer"] += 1
            logits, probs = probabilities_for(np.asarray(validation_indices, dtype=np.int64))
            return {
                "logits": logits, "probabilities": probs,
                "validation_indices": np.asarray(validation_indices, dtype=np.int64),
                "_nested_fit_payload": {"fit_state": np.asarray([len(backbones), int(gate_mode == "learned")], dtype=np.int32)},
            }

        def fake_n_matrix(raw, labels_arg, prompt_keys, source_groups, *, validation_indices, arms, **kwargs):
            counters["n"] += 1
            results = {}
            for arm in arms:
                logits, probs = probabilities_for(np.asarray(validation_indices, dtype=np.int64))
                results[str(arm)] = {
                    "logits": logits, "probabilities": probs,
                    "validation_indices": np.asarray(validation_indices, dtype=np.int64),
                    "_nested_fit_payload": {"fit_state": np.asarray([int(arm)], dtype=np.int32)},
                }
            return {
                "arms": results,
                "heldout_geometry": {str(arm): {"prompt_trace_ratio": 0.88, "between_class_trace_ratio": 0.93} for arm in arms},
            }

        original_model_payload = nested._model_payload

        def fake_nested_fit(voter, *, score_indices, **kwargs):
            counters["nested"] += 1
            indices = np.asarray(score_indices, dtype=np.int64)
            logits, probs = probabilities_for(indices)
            result = {
                "logits": logits, "probabilities": probs, "validation_indices": indices,
                "_nested_fit_payload": {"fit_state": np.asarray([len(voter)], dtype=np.int32)},
            }
            if voter == "C2":
                result["state"] = {"synthetic_state": True}
            return result

        def fake_score_mixer(result, raw, indices, **kwargs):
            return probabilities_for(np.asarray(indices, dtype=np.int64))

        def fake_score_c2(state, passages):
            return np.zeros((len(passages), 18), dtype=np.float32)

        def model_payload(voter, result):
            if voter == "C2":
                return {"synthetic_state": {"seed": np.asarray([17], dtype=np.int32)}}
            return original_model_payload(voter, result)

        replay_oof = _oof(dev, _probabilities(dev))
        replay = {
            "status": "SYNTHETIC_FIXTURE", "dev": dev,
            "probabilities": {}, "b8_voters": [_probabilities(dev)] * 8,
            "archived_a2_oof": replay_oof, "parity": {"status": "SYNTHETIC_FIXTURE"},
        }

        def load_cache(*args, **kwargs):
            self.assertEqual(list(raw_row_index.columns), ["id", "prompt_key", "model", "source_group"])
            return {"row_index": enriched_row_index.copy(), "arrays": arrays, "sha256": cache_digests}

        def run_once(
            root: pathlib.Path, *, skip: bool = False,
            stages: str = ",".join(run.STAGE_ORDER), force_cpu: bool = True,
            max_total_hours: float = 8.0,
        ):
            return run.run_pipeline(
                project_dir=root, stages=stages, force_cpu=force_cpu, epochs=45, svd_dim=8,
                skip_completed=skip, max_total_hours=max_total_hours,
            )

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            patches = (
                mock.patch.object(run.platform, "system", return_value="Linux"),
                mock.patch.object(run.evaluate, "_registry_payload", return_value=(registry, registry_sha)),
                mock.patch.object(contracts, "verify_split_and_admission", return_value=datasets),
                mock.patch.object(contracts, "load_f3_cache_audit", return_value=cache_digests),
                mock.patch.object(contracts, "verify_and_load_frozen_cache", side_effect=load_cache),
                mock.patch.object(factorial, "run_f0_factorial", side_effect=fake_f0),
                mock.patch.object(factorial, "verify_archived_r07_replay", return_value=replay),
                mock.patch.object(factorial, "evaluate_fresh_row04_parity", return_value={"status": "SYNTHETIC_FIXTURE"}),
                mock.patch.object(mixer, "fit_predict_mixer_split", side_effect=fake_mixer),
                mock.patch.object(bounded, "run_track_n_matrix", side_effect=fake_n_matrix),
                mock.patch.object(nested, "_fit_voter", side_effect=fake_nested_fit),
                mock.patch.object(nested, "_score_mixer_result", side_effect=fake_score_mixer),
                mock.patch.object(nested, "score_c2_passages", side_effect=fake_score_c2),
                mock.patch.object(nested, "_model_payload", side_effect=model_payload),
            )
            with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6], patches[7], patches[8], patches[9], patches[10], patches[11], patches[12], patches[13]:
                class ContentionOnce:
                    def __init__(self):
                        self.calls = 0

                    def check(self, *args, **kwargs):
                        self.calls += 1
                        if self.calls == 2:
                            raise contracts.ComputeContentionError({
                                "gpu_id": 4, "reason": "simulated competing GPU process",
                            })

                contention = ContentionOnce()

                def device_profile(*, preferred_gpu, cpu_threads, force_cpu=False):
                    if force_cpu:
                        return "cpu", "cpu", None, 16, {"threadpool_limits_applied": True}
                    return "cuda:0", "cuda:4", 4, 16, {"threadpool_limits_applied": True}

                with mock.patch.object(run, "_select_device_profile", side_effect=device_profile), mock.patch.object(
                    contracts, "ContentionMonitor", return_value=contention,
                ):
                    contention_result = run_once(root / "contention", stages="f1_f2", force_cpu=False)
                self.assertGreaterEqual(contention.calls, 2)
                self.assertEqual(counters["mixer"], 25)
                self.assertTrue(any(
                    item.get("status") == "RETRIED_COMPLETE" and item.get("backend") == "cpu"
                    for item in contention_result["backend_log"]
                ))
                counters.update({"f0": 0, "mixer": 0, "n": 0, "nested": 0})

                first = run_once(root)
                self.assertEqual(first["report"]["schema_version"], "ntl_r08_evaluation_v1")
                self.assertTrue(all(first["stats"][name].complete for name in (
                    *(f"{config_id}@seed-{seed}" for config_id in run._F0_IDS for seed in (20261207, 20261208)),
                    *(config_id for config_id, *_ in run._F1F2_CONFIGS),
                    *(run._N_IDS[arm] for arm in ("10", "11", "12")),
                    "C2_outer", *nested.POOLING_RULES,
                )))
                first_counts = dict(counters)
                self.assertEqual(counters["mixer"], 25)
                self.assertEqual(counters["n"], 5)
                self.assertGreater(counters["nested"], 0)
                manifest_path = root / "runs/NTL-R08/attempt-00/G/calibration_summary.json"
                calibration = contracts.load_validated_json(manifest_path, "r08_report_json", project_root=root)
                self.assertEqual(calibration["fit_counts"]["outer_fits_reused"][nested.VOTERS[1]], 5)
                self.assertEqual(calibration["fit_counts"]["outer_fits_reused"][nested.VOTERS[2]], 5)
                c2_path = root / "runs/NTL-R08/attempt-00/G/C2_outer.parquet"
                self.assertTrue(c2_path.is_file())
                c2 = contracts.load_validated_parquet(c2_path, "r08_oof_parquet", project_root=root)
                self.assertFalse(c2["prompt_id"].str.startswith(("dev::", "p1::", "p2::")).any())
                for oof_path in (root / "runs/NTL-R08/attempt-00").rglob("*.parquet"):
                    oof = contracts.load_validated_parquet(oof_path, "r08_oof_parquet", project_root=root)
                    self.assertFalse(oof["prompt_id"].astype(str).str.startswith(("dev::", "p1::", "p2::")).any(), oof_path)
                    self.assertTrue(set(oof["prompt_id"].astype(str)).issubset(set(dev["prompt_id"].astype(str))), oof_path)
                binding_value = run._resume_bindings(cache_digests=cache_digests, registry_sha=registry_sha)
                for fold in range(5):
                    fold_artifact = run._load_verified_oof_fold(
                        root, root / "runs/NTL-R08", "r08_05_f1_l100_uniform",
                        attempt=0, seed=20261207, fold=fold, bindings=binding_value,
                        expected_backend="cpu", epochs=45, svd_dim=8,
                    )
                    self.assertEqual(sorted(fold_artifact["fold"].unique().tolist()), [fold])
                for fold in range(5):
                    for voter in (nested.VOTERS[1], nested.VOTERS[2]):
                        bundle = run._load_outer_reuse_bundle(
                            root, root / "runs/NTL-R08", attempt=0, voter=voter, fold=fold,
                            bindings=run._resume_bindings(cache_digests=cache_digests, registry_sha=registry_sha),
                            expected_backend="cpu", epochs=45, svd_dim=8,
                        )
                        self.assertIsNotNone(bundle)
                        self.assertEqual(
                            bundle["prediction_node"]["metadata"]["logits_sha256"],
                            nested.canonical_logits_sha256(bundle["logits"]),
                        )
                second = run_once(root, skip=True)
                self.assertTrue(second.get("reused_verified_aggregates"))
                self.assertEqual(counters, first_counts)
                third = run_once(root, stages="eval")
                self.assertTrue(third.get("reused_verified_aggregates"))
                self.assertEqual(counters, first_counts)
                aggregate_names = ("metrics.csv", "paired_bootstrap.csv", "per_class.csv", "aggregate_confusion.json", "report.json")
                self.assertEqual(
                    {name: first["file_sha256"][name] for name in aggregate_names},
                    {name: second["file_sha256"][name] for name in aggregate_names},
                )
                self.assertEqual(second["file_sha256"], third["file_sha256"])

                # A partial cached report is keyed to the exact discovered
                # OOF inventory. A newly completed fold invalidates it.
                partial_root = root / "partial"
                partial = run_once(
                    partial_root, stages="f1_f2,eval", max_total_hours=1e-12,
                )
                partial_manifest_path = partial_root / "runs/NTL-R08/run_manifest.json"
                partial_manifest = contracts.load_validated_json(
                    partial_manifest_path, "r08_manifest_json", project_root=partial_root,
                )
                self.assertEqual(partial_manifest.get("status"), "PARTIAL_BUDGET_STOP")
                old_inventory = partial_manifest["evaluation_cache_signature"]["verified_oof_inventory_sha256"]
                extra_indices = np.flatnonzero(dev["fold"].to_numpy(dtype=np.int64) == 0)
                extra_probabilities = _probabilities(dev.iloc[extra_indices]).copy()
                truth = contracts.LABEL_TO_IDX[str(dev.iloc[extra_indices[0]]["model"])]
                extra_probabilities[0] = (1.0 - 0.7) / 17.0
                extra_probabilities[0, truth] = 0.7
                extra_frame = run._oof_frame(
                    enriched_row_index, extra_probabilities, extra_indices,
                    fold=0, seed=20261207,
                )
                run._save_oof_fold(
                    partial_root, partial_root / "runs/NTL-R08", "r08_05_f1_l100_uniform",
                    extra_frame, attempt=0, seed=20261207, fold=0, backend="cpu",
                    bindings=binding_value, epochs=45, svd_dim=8,
                )
                with mock.patch.object(
                    evaluate, "evaluate_r08_run", wraps=evaluate.evaluate_r08_run,
                ) as evaluate_spy:
                    refreshed = run_once(partial_root, stages="eval")
                self.assertEqual(evaluate_spy.call_count, 1)
                self.assertFalse(refreshed.get("reused_verified_aggregates", False))
                refreshed_manifest = contracts.load_validated_json(
                    partial_manifest_path, "r08_manifest_json", project_root=partial_root,
                )
                self.assertNotEqual(
                    old_inventory,
                    refreshed_manifest["evaluation_cache_signature"]["verified_oof_inventory_sha256"],
                )
                self.assertEqual(counters, first_counts)

    def test_sol5_path_rejection_precedes_artifact_open_and_hash(self):
        registry, _ = self.registry
        reference = _reference()
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            outside = root / "outside.parquet"
            outside.write_bytes(b"not a parquet file")
            with mock.patch.object(contracts, "load_validated_parquet", wraps=contracts.load_validated_parquet) as load_spy, mock.patch.object(
                contracts, "sha256_file", wraps=contracts.sha256_file
            ) as hash_spy:
                with self.assertRaises(ValueError):
                    evaluate.evaluate_r08_run(
                        {"r08_05_f1_l100_uniform": outside}, project_root=root,
                        registry=registry, reference=reference, expected_n=len(reference),
                    )
                self.assertEqual(load_spy.call_count, 0)
                self.assertEqual(hash_spy.call_count, 0)

            forbidden = root / "runs" / "NTL-R08" / "bad.csv"
            forbidden.parent.mkdir(parents=True)
            forbidden.write_text("x", encoding="utf-8")
            with mock.patch.object(contracts, "load_validated_parquet", wraps=contracts.load_validated_parquet) as load_spy, mock.patch.object(
                contracts, "sha256_file", wraps=contracts.sha256_file
            ) as hash_spy:
                with self.assertRaises(ValueError):
                    evaluate.evaluate_r08_run(
                        {"r08_05_f1_l100_uniform": forbidden}, project_root=root,
                        registry=registry, reference=reference, expected_n=len(reference),
                    )
                self.assertEqual(load_spy.call_count, 0)
                self.assertEqual(hash_spy.call_count, 0)

    def test_registry_rejects_unknown_and_incomplete_oof_is_not_claimed(self):
        registry, _ = self.registry
        reference = _reference()
        with self.assertRaisesRegex(ValueError, "unregistered"):
            evaluate.evaluate_r08_run(
                {"r08_99_not_registered": _oof(reference, _probabilities(reference))},
                project_root=ROOT, registry=registry, reference=reference, expected_n=len(reference),
            )

        incomplete = _oof(reference.iloc[:-18].reset_index(drop=True), _probabilities(reference)[:-18])
        result = evaluate.evaluate_r08_run(
            {"r08_05_f1_l100_uniform": incomplete}, project_root=ROOT,
            registry=registry, reference=reference, expected_n=len(reference),
        )
        stats = result["stats"]["r08_05_f1_l100_uniform"]
        self.assertEqual(stats.status, "INCOMPLETE")
        self.assertNotIn("r08_05_f1_l100_uniform", result["report"]["complete_oof_claims"])

        missing_fold = _oof(reference, _probabilities(reference)).drop(columns="fold")
        result = evaluate.evaluate_r08_run(
            {"r08_05_f1_l100_uniform": missing_fold}, project_root=ROOT,
            registry=registry, reference=reference, expected_n=len(reference),
        )
        self.assertEqual(result["stats"]["r08_05_f1_l100_uniform"].status, "INCOMPLETE")

    def test_fixed_nine_voter_overlay_and_hypothesis_verdict_boundaries(self):
        reference = _reference()
        base = _probabilities(reference, correct_mass=0.72)
        voters = [np.roll(base, shift=index % 3, axis=1) for index in range(8)]
        arm = np.roll(base, shift=1, axis=1)
        overlay = evaluate.build_b8_overlay(voters, arm)
        canonical = [evaluate.canonicalize_probability_matrix(value) for value in (*voters, arm)]
        logp = np.mean(np.stack([np.log(value) for value in canonical], axis=0), axis=0, dtype=np.float64)
        logp -= logp.max(axis=1, keepdims=True)
        expected = np.exp(logp)
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(overlay, expected, atol=1e-15, rtol=0.0)

        # Synthetic exact C9 fixture: exactly 406 correct rows and a solved
        # two-point true-class probability distribution with the frozen LL.
        n_prompts = 50
        labels = np.tile(np.arange(18, dtype=np.int64), n_prompts)
        prompt_index = np.repeat(np.arange(n_prompts), 18)
        archived_reference = pd.DataFrame({
            "id": [f"c9-{prompt:02d}-{klass:02d}" for prompt in range(n_prompts) for klass in range(18)],
            "prompt_id": [f"c9-prompt-{prompt:02d}" for prompt in prompt_index],
            "fold": np.repeat(np.arange(5), 180),
            "y_true": [contracts.LABELS[int(value)] for value in labels],
        })
        ll_target = 1.6987145069241831
        correct_mass = 0.8
        wrong_mass = float(np.exp((-900.0 * ll_target - 406.0 * np.log(correct_mass)) / 494.0))
        c9 = np.empty((900, 18), dtype=np.float64)
        correct = np.arange(900) < 406
        c9[correct] = (1.0 - correct_mass) / 17.0
        c9[np.flatnonzero(correct), labels[correct]] = correct_mass
        for row in np.flatnonzero(~correct):
            truth = int(labels[row])
            prediction = (truth + 1) % 18
            c9[row] = wrong_mass / 16.0
            c9[row, truth] = wrong_mass
            c9[row, prediction] = 1.0 - 2.0 * wrong_mass
        c9 /= c9.sum(axis=1, keepdims=True)
        replayed_c9 = evaluate.build_b8_overlay([c9] * 8, c9)
        replay_stats = evaluate.compute_predictor_stats(
            archived_reference, replayed_c9, name="C9_synthetic",
            folds=archived_reference["fold"].to_numpy(), expected_n=900,
        )
        self.assertEqual(replay_stats.hits, 406)
        self.assertAlmostEqual(replay_stats.ba, 0.4511111111111112, delta=1e-12)
        self.assertAlmostEqual(replay_stats.ll, 1.6987145069241831, delta=1e-12)

        complete = evaluate.compute_predictor_stats(reference, base, name="complete")
        stats = {key: complete for key in (
            "r08_07_f1_encoders_learned", "G_equal_raw", "G_equal_temp", "G_reliability_gated"
        )}
        def comparison(delta_hits=10.0, delta_ll=0.0, low=0.001, high=0.02, status="COMPLETE"):
            return {"status": status, "delta_hits": delta_hits, "delta_ba": delta_hits / 18,
                    "delta_ll": delta_ll, "ci_ba_low": low, "ci_ll_high": high}

        names = (
            ("r08_09_f2_learned", "r08_08_f2_uniform_n_raw"),
            ("r08_08_f2_uniform_n_raw", "r08_05_f1_l100_uniform"),
            ("r08_06_f1_f2_no14b_learned", "r08_09_f2_learned"),
            ("r08_06_f1_f2_no14b_learned__B8_overlay", "ref_C9"),
        )
        comparisons = {pair: comparison(10, 0.0, 0.001) for pair in names}
        h1 = evaluate._h1_verdicts(stats, comparisons)
        self.assertEqual(h1["status"], "PASS")
        comparisons[names[0]] = comparison(8, 0.0, 0.001)
        self.assertEqual(evaluate._h1_verdicts(stats, comparisons)["status"], "POINT_MISS")
        comparisons[names[0]] = comparison(10, 0.0, 0.0)
        self.assertEqual(evaluate._h1_verdicts(stats, comparisons)["status"], "IMPRECISE_CI")

        h2_pairs = {
            # The +0.01 LL cutoff applies only to Row 10/11 comparisons.
            ("r08_12_n_discriminative_dual", "r08_08_f2_uniform_n_raw"): comparison(6, 0.02),
            ("r08_12_n_discriminative_dual", "r08_10_n_whole_soft_nap"): comparison(1, 0.0),
            ("r08_12_n_discriminative_dual", "r08_11_n_matched_random"): comparison(1, 0.0),
            ("r08_12_n_discriminative_dual", "r08_04_f0_whitened_supcon@seed-20261207"): comparison(1, 0.0),
        }
        geometry = {"r08_12_n_discriminative_dual": {"prompt_trace_ratio": 0.90, "between_class_trace_ratio": 0.90}}
        self.assertEqual(evaluate._h2_verdicts(stats, h2_pairs, geometry)["status"], "PASS")
        h2_pairs[("r08_12_n_discriminative_dual", "r08_10_n_whole_soft_nap")] = comparison(1, 0.010001)
        self.assertEqual(
            evaluate._h2_verdicts(stats, h2_pairs, geometry)["components"]["row12_vs_row10"]["status"],
            "POINT_MISS",
        )
        h2_pairs[("r08_12_n_discriminative_dual", "r08_10_n_whole_soft_nap")] = comparison(1, 0.0)
        h2_pairs[("r08_12_n_discriminative_dual", "r08_11_n_matched_random")] = comparison(1, 0.010001)
        self.assertEqual(
            evaluate._h2_verdicts(stats, h2_pairs, geometry)["components"]["row12_vs_row11"]["status"],
            "POINT_MISS",
        )
        h2_pairs[("r08_12_n_discriminative_dual", "r08_11_n_matched_random")] = comparison(1, 0.0)
        geometry["r08_12_n_discriminative_dual"]["prompt_trace_ratio"] = 0.91
        self.assertEqual(evaluate._h2_verdicts(stats, h2_pairs, geometry)["components"]["heldout_geometry"]["status"], "POINT_MISS")

        h3_pairs = {
            ("G_equal_temp", "G_equal_raw"): comparison(-1, -0.03, low=0.0, high=-0.001),
            ("G_reliability_gated", "G_equal_temp"): comparison(-1, -0.02, low=0.0, high=-0.001),
        }
        h3 = evaluate._h3_verdicts(stats, h3_pairs)
        self.assertEqual(h3["status"], "PASS")
        self.assertEqual(h3["retention"]["selected_predictor"], "G_reliability_gated")
        h3_pairs[("G_reliability_gated", "G_equal_temp")] = comparison(-1, -0.005, low=0.0, high=-0.001)
        self.assertEqual(evaluate._h3_verdicts(stats, h3_pairs)["retention"]["selected_predictor"], "G_equal_temp")
        h3_pairs[("G_equal_temp", "G_equal_raw")] = comparison(-1, -0.03, low=0.0, high=0.001)
        self.assertEqual(evaluate._h3_verdicts(stats, h3_pairs)["components"]["temperature_vs_raw"]["status"], "IMPRECISE_CI")
        h3_pairs[("G_equal_temp", "G_equal_raw")] = comparison(-1, -0.01, low=0.0, high=-0.001)
        fallback = evaluate._h3_verdicts(stats, h3_pairs)
        self.assertEqual(fallback["components"]["temperature_vs_raw"]["status"], "POINT_MISS")
        self.assertEqual(fallback["retention"]["selected_predictor"], "G_equal_raw")
        # Even a strong gated-vs-temp contrast is not evaluated or selected
        # when the first-stage temperature model misses its target.
        h3_pairs[("G_reliability_gated", "G_equal_temp")] = comparison(-2, -0.03, low=0.0, high=-0.001)
        gated_blocked = evaluate._h3_verdicts(stats, h3_pairs)
        self.assertEqual(gated_blocked["components"]["gated_vs_temperature"]["status"], "NOT_EVALUATED")
        self.assertEqual(gated_blocked["retention"]["selected_predictor"], "G_equal_raw")

    def test_synthetic_staged_cli_writes_only_aggregate_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            with mock.patch("sys.stdout", new=io.StringIO()):
                exit_code = run.main([
                    "--project-dir", str(root), "--runs-dir", "runs/NTL-R08",
                    "--research-dir", "research/NTL-R08", "--stages", ",".join(run.STAGE_ORDER),
                    "--force-cpu", "--epochs", "1", "--svd-dim", "8", "--synthetic",
                ])
            self.assertEqual(exit_code, 0)
            expected = (
                root / "research/NTL-R08/metrics.csv",
                root / "research/NTL-R08/paired_bootstrap.csv",
                root / "research/NTL-R08/per_class.csv",
                root / "research/NTL-R08/aggregate_confusion.json",
                root / "research/NTL-R08/report.json",
                root / "runs/NTL-R08/run_manifest.json",
            )
            for path in expected:
                self.assertTrue(path.is_file(), path)
                self.assertGreater(path.stat().st_size, 0, path)
            pd.read_csv(expected[0])
            pd.read_csv(expected[1])
            pd.read_csv(expected[2])
            json.loads(expected[3].read_text(encoding="utf-8"))
            report = json.loads(expected[4].read_text(encoding="utf-8"))
            manifest = json.loads(expected[5].read_text(encoding="utf-8"))
            self.assertTrue(report["aggregate_only"])
            self.assertTrue(manifest["synthetic_only"])
            blob = b"".join(path.read_bytes() for path in expected)
            self.assertNotIn(b"pickle", blob.lower())
            self.assertNotIn(b"synthetic-prompt", blob)
            self.assertNotIn(b"synthetic-00-00", blob)


if __name__ == "__main__":
    unittest.main()

