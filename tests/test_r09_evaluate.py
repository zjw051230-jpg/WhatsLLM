"""Fast deterministic coverage for the NTL-R09 evaluator and runner wiring."""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib
import tempfile
import unittest
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r09 import contracts, evaluate, run


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


def make_reference() -> pd.DataFrame:
    rows = []
    for prompt in range(50):
        for class_index, label in enumerate(contracts.LABELS):
            rows.append({
                "id": f"row-{prompt:02d}-{class_index:02d}",
                "prompt_id": f"prompt-{prompt:02d}",
                "model": label,
                "fold": prompt // 10,
                "text": f"Prompt {prompt} response with punctuation!",
            })
    return pd.DataFrame(rows)


def clean_probabilities(reference: pd.DataFrame) -> np.ndarray:
    labels = np.asarray([contracts.LABEL_TO_IDX[str(label)] for label in reference["model"]], dtype=np.int64)
    values = np.full((len(reference), contracts.NUM_CLASSES), 0.1 / 17.0, dtype=np.float64)
    values[np.arange(len(reference)), labels] = 0.9
    return values


def cached_stats(
    name: str,
    prompt_hits: np.ndarray | None = None,
    prompt_ll: np.ndarray | None = None,
    *,
    backend: str = "cpu",
) -> evaluate.PredictorStats:
    hits = np.zeros(50, dtype=np.int64) if prompt_hits is None else np.asarray(prompt_hits, dtype=np.int64)
    ll = np.zeros(50, dtype=np.float64) if prompt_ll is None else np.asarray(prompt_ll, dtype=np.float64)
    return evaluate.PredictorStats(
        name=name,
        config_id=name,
        status="COMPLETE",
        n_rows=900,
        n_prompts=50,
        prompt_ids=tuple(f"prompt-{index:02d}" for index in range(50)),
        prompt_hits=hits,
        prompt_ll=ll,
        hits=int(hits.sum(dtype=np.int64)),
        ba=float(hits.sum(dtype=np.int64) / 900.0),
        metadata={"backend_profile": (backend,)},
    )


class TestR09CanonicalMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reference = make_reference()
        cls.probabilities = clean_probabilities(cls.reference)

    def test_sol7_identity_and_distinct_same_name(self) -> None:
        values = np.full(50, 9, dtype=np.int64)
        same = cached_stats("display-name", values, np.full(50, 1.25))
        result = evaluate.compare_predictors_bootstrap(same, same, num_draws=3)
        for key in (
            "delta_ba", "delta_hits", "delta_ll", "ci_low", "ci_high", "ci_ba_low", "ci_ba_high",
            "ci_hits_low", "ci_hits_high", "ci_ll_low", "ci_ll_high", "frac_pos", "frac_neg",
        ):
            self.assertIs(type(result[key]), float)
            self.assertEqual(result[key], 0.0, key)
        self.assertIs(type(result["frac_tie"]), float)
        self.assertEqual(result["frac_tie"], 1.0)
        self.assertTrue(result["self_comparison"])

        left_hits = np.full(50, 10, dtype=np.int64)
        right_hits = np.full(50, 9, dtype=np.int64)
        left = cached_stats("same-name", left_hits, np.full(50, 1.0))
        right = cached_stats("same-name", right_hits, np.full(50, 1.0))
        draws = np.tile(np.arange(50, dtype=np.int64), (5, 1))
        distinct = evaluate.compare_predictors_bootstrap("same-name", left, "same-name", right, draws=draws)
        self.assertFalse(distinct["self_comparison"])
        self.assertEqual(distinct["delta_hits"], 50.0)
        self.assertAlmostEqual(distinct["delta_ba"], 50.0 / 900.0)

    def test_integer_hit_sum_keeps_float_residual_as_exact_tie(self) -> None:
        sign_order = [
            -1, 1, 1, -1, 1, -1, 1, 1, -1, -1, -1, 1, 1, -1, -1, 1, 1, -1,
            -1, -1, -1, -1, 1, 1, -1, 1, 1, 1, 1, -1, -1, -1, 1, 1, -1, 1,
            1, -1, 1, 1, -1, -1, -1, -1, 1, 1, -1, 1, -1, 1,
        ]
        draw = np.asarray([[0 if sign > 0 else 1 for sign in sign_order]], dtype=np.int64)
        delta = np.zeros(50, dtype=np.int64)
        delta[0], delta[1] = 1, -1
        left_hits = np.full(50, 9, dtype=np.int64) + delta
        right_hits = np.full(50, 9, dtype=np.int64)
        left, right = cached_stats("integer-tie", left_hits), cached_stats("integer-tie", right_hits)
        naive_float_sum = np.sum((delta[draw[0]].astype(np.float64) / 18.0), dtype=np.float64)
        self.assertNotEqual(naive_float_sum, 0.0)
        result = evaluate.compare_predictors_bootstrap(left, right, draws=draw)
        self.assertEqual(result["frac_tie"], 1.0)
        self.assertEqual(result["frac_pos"], 0.0)
        self.assertEqual(result["frac_neg"], 0.0)
        self.assertEqual(result["ci_hits_low"], 0.0)
        self.assertEqual(result["ci_hits_high"], 0.0)

    def test_fractional_log_loss_uses_prompt_means(self) -> None:
        prompt_ll = np.zeros(50, dtype=np.float64)
        prompt_ll[:3] = (0.125, 0.25, 0.5)
        left = cached_stats("ll", np.full(50, 9), prompt_ll)
        right = cached_stats("ll", np.full(50, 9), np.zeros(50, dtype=np.float64))
        draws = np.zeros((1, 50), dtype=np.int64)
        result = evaluate.compare_predictors_bootstrap(left, right, draws=draws)
        self.assertEqual(left.prompt_ll.dtype, np.float64)
        self.assertAlmostEqual(result["delta_ll"], (0.125 + 0.25 + 0.5) / 50.0)
        self.assertEqual(result["ci_ll_low"], 0.125)
        self.assertEqual(result["ci_ll_high"], 0.125)

    def test_validation_tie_break_and_text_slices(self) -> None:
        clean = evaluate.compute_predictor_stats(self.reference, self.probabilities)
        self.assertEqual(clean.hits, 900)
        self.assertEqual(clean.prompt_hits.dtype, np.int64)
        self.assertEqual(clean.prompt_ll.dtype, np.float64)
        self.assertEqual(clean.probabilities.dtype, np.float64)
        self.assertIn("word_length_quartile", clean.slices)
        self.assertIn("format_flags", clean.slices)
        self.assertEqual(set(clean.slices["format_flags"]), {"markdown", "code", "list", "punctuation"})

        tied = evaluate.compute_predictor_stats(self.reference, np.ones((900, 18), dtype=np.float64))
        self.assertTrue(np.all(tied.y_pred == 0))

        bad = self.probabilities.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ValueError):
            evaluate.compute_predictor_stats(self.reference, bad)
        bad = self.probabilities.copy()
        bad[0, 0] = -0.1
        with self.assertRaises(ValueError):
            evaluate.compute_predictor_stats(self.reference, bad)
        with self.assertRaises(ValueError):
            evaluate.compute_predictor_stats(self.reference, self.probabilities[:-1])
        duplicate_ids = self.reference.copy()
        duplicate_ids.loc[1, "id"] = duplicate_ids.loc[0, "id"]
        with self.assertRaises(ValueError):
            evaluate.compute_predictor_stats(duplicate_ids, self.probabilities)
        with self.assertRaises(ValueError):
            evaluate.compute_predictor_stats(self.reference.iloc[:-1].copy(), self.probabilities[:-1], expected_n=900)

    def test_incomplete_sources_do_not_receive_scores(self) -> None:
        result = evaluate.evaluate_r09_run(
            {"R09-D04": {"status": "INCOMPLETE", "reason": "missing held-out fold"}},
            project_root=PROJECT_ROOT,
            reference=self.reference,
            expected_n=900,
            registry={},
            archived_replay={},
        )
        predictor = result["stats"]["R09-D04"]
        self.assertEqual(predictor.status, "INCOMPLETE")
        self.assertIsNone(predictor.hits)
        self.assertEqual(result["report"]["complete_predictor_count"], 0)

    def test_exact_nine_voter_overlay(self) -> None:
        voters = []
        for offset in range(8):
            value = np.full((900, 18), 0.0, dtype=np.float64)
            chosen = (np.arange(900) + offset) % 18
            value[np.arange(900), chosen] = 0.7
            value += 0.3 / 18.0
            voters.append(value)
        arm = np.full((900, 18), 1.0 / 18.0, dtype=np.float64)
        observed = evaluate.build_b8_overlay(voters, arm)
        canonical = [evaluate.canonicalize_probability_matrix(item) for item in [*voters, arm]]
        log_pool = np.mean(np.stack([np.log(item) for item in canonical]), axis=0, dtype=np.float64)
        expected = np.exp(log_pool - np.max(log_pool, axis=1, keepdims=True))
        expected /= expected.sum(axis=1, keepdims=True, dtype=np.float64)
        np.testing.assert_allclose(observed, expected, rtol=0.0, atol=1e-15)
        with self.assertRaises(ValueError):
            evaluate.build_b8_overlay(voters[:7], arm)

    def test_archived_anchor_recomputation(self) -> None:
        archive = contracts.verify_r09_archived_anchors(PROJECT_ROOT)
        result = evaluate.evaluate_r09_run(
            {}, project_root=PROJECT_ROOT, reference=archive["dev"], expected_n=900,
            registry={}, archived_replay=archive,
        )
        expected = {
            "ref_7g": 371, "ref_B8": 384, "ref_C9": 406,
            "r08_Row10_B8": 411, "r08_Row06_B8": 405, "r08_Row07_standalone": 377,
        }
        for name, hits in expected.items():
            self.assertEqual(result["stats"][name].hits, hits)
            self.assertEqual(result["stats"][name].metadata["backend_profile"], ("ARCHIVED_FROZEN",))
        self.assertAlmostEqual(result["stats"]["r08_Row10_B8"].ll, contracts.ROW10_B8_LL_PIN, places=12)

    def test_primary_d04_overlay_never_substitutes_secondary_seed(self) -> None:
        archive = contracts.verify_r09_archived_anchors(PROJECT_ROOT)
        reference = archive["dev"]
        probabilities = clean_probabilities(reference)
        oof = reference[["id", "prompt_id", "model", "fold"]].rename(columns={"model": "y_true"}).copy()
        for index in range(18):
            oof[f"prob_{index}"] = probabilities[:, index]
        secondary_name = "R09-D04_temp__B8_overlay@seed-20261208"
        result = evaluate.evaluate_r09_run(
            {secondary_name: oof}, project_root=PROJECT_ROOT, reference=reference, expected_n=900,
            registry={}, archived_replay=archive,
        )
        self.assertTrue(result["stats"][secondary_name].complete)
        self.assertIsNone(evaluate._find_stats(result["stats"], "R09-D04_temp__B8_overlay"))
        self.assertNotEqual(result["report"]["primary_contrast"]["status"], "COMPLETE")
        self.assertIsNone(result["report"]["primary_predictor_hits"])

    def test_aggregate_bundle_is_stamped_hashed_and_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            aggregate_dir = root / "research/NTL-R09/aggregates/eval-test"
            manifest_path = root / "runs/NTL-R09/eval-test-aggregate-manifest.json"
            result = evaluate.evaluate_r09_run(
                {"R09-D04": self.probabilities}, project_root=root, output_dir=aggregate_dir,
                run_manifest_path=manifest_path, reference=self.reference, expected_n=900,
                registry={}, archived_replay={},
                resource_ledger_path=root / "runs/NTL-R09/resource_ledger.json",
            )
            expected_files = {
                "metrics.csv", "paired_bootstrap.csv", "per_class.csv", "aggregate_confusion.json",
                "mechanism_ablation.json", "report.json",
            }
            self.assertEqual(set(result["aggregate_sha256"]), expected_files)
            self.assertTrue(all(pathlib.Path(path).is_file() for path in result["aggregate_paths"].values()))
            for filename in expected_files:
                payload = (aggregate_dir / filename).read_bytes()
                self.assertNotIn(b"Prompt", payload)
                if filename.endswith(".json"):
                    document = json.loads(payload)
                    self.assertEqual(document["scope_tag"], contracts.SCOPE_TAG)
                    self.assertEqual(document["submission_clearance"], contracts.SUBMISSION_CLEARANCE)
                else:
                    table = pd.read_csv(aggregate_dir / filename)
                    self.assertTrue(table["scope_tag"].eq(contracts.SCOPE_TAG).all())
                    self.assertTrue(table["submission_clearance"].eq(contracts.SUBMISSION_CLEARANCE).all())
            report = json.loads((aggregate_dir / "report.json").read_text(encoding="utf-8"))
            ledger_path = report["resource_ledger_path"]
            self.assertEqual(ledger_path, "runs/NTL-R09/resource_ledger.json")
            self.assertFalse(ledger_path.startswith("/"))
            self.assertNotIn("/home/", ledger_path)
            self.assertNotIn("/Users/", ledger_path)
            outside_result = evaluate.evaluate_r09_run(
                {}, project_root=root, reference=self.reference, expected_n=900,
                registry={}, archived_replay={},
                resource_ledger_path=root.parent / "external" / "private-ledger.json",
            )
            self.assertEqual(outside_result["report"]["resource_ledger_path"], "private-ledger.json")
            for sibling in expected_files - {"report.json"}:
                self.assertEqual(report["file_sha256"][sibling], result["aggregate_sha256"][sibling])
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["sanitized_bundle_manifest"]["contains_raw_text"], False)
            self.assertEqual(manifest["sanitized_bundle_manifest"]["contains_row_level_oof_or_labels"], False)
            self.assertEqual(manifest["sanitized_bundle_manifest"]["contains_secrets"], False)


class TestR09BootstrapAndVerdicts(unittest.TestCase):
    def test_verdict_classifier_states_and_boundary(self) -> None:
        self.assertEqual(evaluate.classify_verdict(available=False), "UNAVAILABLE")
        self.assertEqual(evaluate.classify_verdict(available=True, point_pass=False), "POINT_MISS")
        self.assertEqual(evaluate.classify_verdict(available=True, point_pass=True, ci_pass=False), "IMPRECISE")
        self.assertEqual(evaluate.classify_verdict(available=True, point_pass=True, ci_pass=True), "PASS")
        self.assertEqual(evaluate.classify_verdict(available=True, point_pass=True, negative=True), "NEGATIVE")

    def test_practical_strong_guards_and_mixed_backends(self) -> None:
        baseline = evaluate.PredictorStats(
            name="r08_Row10_B8", config_id="r08_Row10_B8", status="COMPLETE", n_rows=900,
            n_prompts=50, hits=411, ba=411 / 900, per_class_hits=np.asarray([23] * 15 + [22] * 3),
            per_fold_hits={0: 82, 1: 82, 2: 82, 3: 82, 4: 83},
            family_recall={"f1": 0.5, "f2": 0.5}, metadata={"backend_profile": ("ARCHIVED_FROZEN",)},
        )
        candidate = evaluate.PredictorStats(
            name="R09-D04_temp__B8_overlay", config_id="R09-D04_temp__B8_overlay", status="COMPLETE",
            n_rows=900, n_prompts=50, hits=423, ba=0.47,
            per_class_hits=baseline.per_class_hits + np.asarray([1] * 12 + [0] * 6),
            per_fold_hits={0: 84, 1: 84, 2: 84, 3: 84, 4: 87},
            family_recall={"f1": 0.51, "f2": 0.51}, metadata={"backend_profile": ("cpu",)},
        )
        comparison = {
            "status": "COMPLETE", "name_a": candidate.name, "name_b": baseline.name,
            "delta_hits": 12.0, "delta_ll": -0.01, "ci_ba_low": 0.001,
            "ci_hits_high": 15.0, "backend_mixed": False,
        }
        practical = evaluate._practical_confirmation(candidate, baseline, comparison)
        self.assertEqual(practical["verdict"], "PASS")
        strong = evaluate._strong_evidence(candidate, comparison, practical, same_backend_mechanism_pass=True)
        self.assertEqual(strong["verdict"], "PASS")

        class_guard = evaluate.PredictorStats(
            **{**candidate.__dict__, "per_class_hits": baseline.per_class_hits + np.asarray([-6] + [2] * 6 + [0] * 11)},
        )
        guarded = evaluate._practical_confirmation(class_guard, baseline, comparison)
        self.assertFalse(guarded["gates"]["max_single_class_loss_at_most_5"])
        family_guard = evaluate.PredictorStats(
            **{**candidate.__dict__, "family_recall": {"f1": 0.40, "f2": 0.5}},
        )
        guarded_family = evaluate._practical_confirmation(family_guard, baseline, comparison)
        self.assertFalse(guarded_family["gates"]["max_family_recall_loss_pp_at_most_5"])

        mixed = {**comparison, "backend_mixed": True}
        self.assertEqual(evaluate._pair_verdict(mixed)["verdict"], "UNAVAILABLE")
        fresh_a = cached_stats("fresh", np.full(50, 9), backend="cpu")
        fresh_b = cached_stats("fresh", np.full(50, 8), backend="cuda:4")
        backend_comp = evaluate.compare_predictors_bootstrap(
            "fresh", fresh_a, "fresh", fresh_b, draws=np.tile(np.arange(50, dtype=np.int64), (2, 1)),
        )
        self.assertTrue(backend_comp["backend_mixed"])
        archived = cached_stats("ref_B8", np.full(50, 9), backend="ARCHIVED_FROZEN")
        archived_comp = evaluate.compare_predictors_bootstrap(
            "fresh", fresh_a, "ref_B8", archived, draws=np.tile(np.arange(50, dtype=np.int64), (2, 1)),
        )
        self.assertFalse(archived_comp["backend_mixed"])

    def test_seeded_mechanisms_and_c04_support_gate(self) -> None:
        stats = {
            "R09-A02@seed-20261207": cached_stats("R09-A02@seed-20261207", np.full(50, 10)),
            "R09-A01@seed-20261207": cached_stats("R09-A01@seed-20261207", np.full(50, 9)),
            "R09-A02@seed-20261208": cached_stats("R09-A02@seed-20261208", np.full(50, 11)),
            "R09-A01@seed-20261208": cached_stats("R09-A01@seed-20261208", np.full(50, 9)),
        }
        comparisons, _verdicts = evaluate._registered_mechanism_comparisons(
            stats, np.tile(np.arange(50, dtype=np.int64), (3, 1)),
        )
        rows = {row.get("contrast_id"): row for row in comparisons if row.get("contrast_id", "").startswith("A_order_vs_marginal")}
        self.assertEqual(rows["A_order_vs_marginal"]["delta_hits"], 50.0)
        self.assertEqual(rows["A_order_vs_marginal_seed_20261208"]["delta_hits"], 100.0)

        overlay_07 = cached_stats("R09-D04_temp@seed-20261207__B8_overlay", np.full(50, 10))
        overlay_08 = cached_stats("R09-D04_temp@seed-20261208__B8_overlay", np.full(50, 11))
        overlay_stats = {overlay_07.name: overlay_07, overlay_08.name: overlay_08}
        self.assertIs(evaluate._find_stats(overlay_stats, "D04_temp__B8_overlay"), overlay_07)
        self.assertIs(evaluate._find_stats(overlay_stats, "D04_temp__B8_overlay@seed-20261208"), overlay_08)

        adequate = {
            "status": "COMPLETE", "delta_hits": 10.0, "delta_ll": 0.0,
            "ci_ba_low": 0.01, "backend_mixed": False,
            "supported_two_component_classes_by_fold": {str(fold): 9 for fold in range(5)},
        }
        self.assertEqual(evaluate._pair_verdict(adequate, min_hits=5.0, min_supported_classes=9)["verdict"], "PASS")
        inadequate = {
            **adequate,
            "supported_two_component_classes_by_fold": {**adequate["supported_two_component_classes_by_fold"], "4": 8},
        }
        failed = evaluate._pair_verdict(inadequate, min_hits=5.0, min_supported_classes=9)
        self.assertEqual(failed["verdict"], "POINT_MISS")
        self.assertFalse(failed["gates"]["supported_classes"])

    def test_seed_replication_requires_distinct_second_seed_and_missing_seed_stays_missing(self) -> None:
        baseline = cached_stats("r08_Row10_B8", np.full(50, 8), backend="ARCHIVED_FROZEN")
        baseline.hits = 411
        baseline.per_class_hits = np.asarray([23] * 15 + [22] * 3, dtype=np.int64)
        baseline.per_fold_hits = {0: 82, 1: 82, 2: 82, 3: 82, 4: 83}
        baseline.family_recall = {"f": 0.5}
        candidate = cached_stats("R09-A02@seed-20261207", np.full(50, 9))
        candidate.hits = 420
        candidate.per_class_hits = baseline.per_class_hits + np.asarray([1] * 9 + [0] * 9, dtype=np.int64)
        candidate.per_fold_hits = {0: 91, 1: 86, 2: 81, 3: 81, 4: 81}
        candidate.family_recall = {"f": 0.5}
        stats = {baseline.name: baseline, candidate.name: candidate}
        self.assertIsNone(evaluate._find_stats(stats, "R09-A02@seed-20261208"))
        comparison = {
            "name_a": candidate.name, "name_b": baseline.name, "status": "COMPLETE",
            "delta_hits": 9.0, "delta_ll": 0.0, "ci_ba_low": 0.001, "backend_mixed": False,
        }
        single_seed = evaluate._all_hypothesis_verdicts(stats, [comparison], {})
        practical = single_seed["candidates"][candidate.name]["practical_confirmation"]
        self.assertEqual(practical["confirmation_status"], "FAIL")
        self.assertEqual(practical["verdict"], "POINT_MISS")
        self.assertFalse(practical["gates"]["fold_or_seed_stability"])

        second = cached_stats("R09-A02@seed-20261208", np.full(50, 9))
        second.hits = 412
        second.per_class_hits = candidate.per_class_hits.copy()
        second.per_fold_hits = {0: 84, 1: 83, 2: 83, 3: 82, 4: 80}
        second.family_recall = {"f": 0.5}
        replicated = evaluate._all_hypothesis_verdicts(
            {**stats, second.name: second}, [comparison], {},
        )
        practical_replicated = replicated["candidates"][candidate.name]["practical_confirmation"]
        self.assertEqual(practical_replicated["confirmation_status"], "PASS")
        self.assertTrue(practical_replicated["gates"]["fold_or_seed_stability"])

    def test_overlay_deduplication_keeps_each_seed(self) -> None:
        reference = make_reference()
        probabilities = clean_probabilities(reference)
        registry = {"frozen_base_configs": [{"config_id": "R09-A01", "b8_overlay": True}]}
        voters = [np.full((900, 18), 1.0 / 18.0, dtype=np.float64) for _ in range(8)]
        stats = {}
        for seed in (20261207, 20261208):
            name = f"R09-A01@seed-{seed}"
            stats[name] = evaluate.compute_predictor_stats(
                reference, probabilities, name=name, config_id=name,
            )
        evaluate._CURRENT_REFERENCE = reference
        evaluate._create_registered_overlays(stats, registry, voters)
        overlays = [name for name in stats if "__B8_overlay" in name]
        self.assertEqual(len(overlays), 2)
        self.assertTrue(any("seed-20261207" in name for name in overlays))
        self.assertTrue(any("seed-20261208" in name for name in overlays))


class TestR09RunnerWiring(unittest.TestCase):
    def test_g_rejects_provenance_rebuilt_from_global_oof_slices(self) -> None:
        dev = make_reference()
        oof = dev[["id", "prompt_id", "model", "fold"]].rename(columns={"model": "y_true"}).copy()
        for index in range(18):
            oof[f"logit_{index}"] = 0.0
        context = {
            "predictors": {"R09-A02@seed-20261207": oof, "R09-C02@seed-20261207": oof},
            "track_a_inner": {1: {"A02": oof.loc[oof["fold"].isin((0, 1))]}},
            "track_c_inner": {20261207: {1: {"R09-C02": oof.loc[oof["fold"].isin((0, 1))]}}},
        }
        self.assertEqual(run._assemble_g_candidate_bundles(context), [])
        context["g_candidate_bundles"] = [{
            "registry_id": "R09-A02", "track": "A", "source_scope": "outer_oof",
            "global_oof": oof, "inner": {}, "outer": {},
        }]
        with self.assertRaisesRegex(ValueError, "global OOF"):
            run._assemble_g_candidate_bundles(context)

    def test_persisted_pair_lineage_matches_fresh_and_resumed_g_inputs(self) -> None:
        from tests.test_r09_d_convergence import _candidate_bundle
        from whatsllm.experiments.r09 import track_d_convergence

        dev = make_reference()
        fold_ids = {
            fold: dev.loc[dev["fold"].eq(fold), "id"].astype(str).tolist()
            for fold in range(5)
        }
        label_indices = {
            str(row.id): int(contracts.LABEL_TO_IDX[str(row.model)])
            for row in dev.loc[:, ["id", "model"]].itertuples(index=False)
        }
        candidate_specs = (
            ("R09-A02", "A", False), ("R09-A03", "A", True),
            ("R09-A04", "A", False), ("R09-A05", "A", False),
            ("R09-C02", "C", False), ("R09-C04", "C", False),
            ("R09-D03", "D", False), ("R09-D04", "D", False),
        )
        candidates = []
        for registry_id, track, wrong in candidate_specs:
            candidate = _candidate_bundle(registry_id, track, fold_ids, label_indices, wrong=wrong)
            candidate["provenance_voter"] = registry_id
            candidate["fit_artifacts"] = {
                "producer": "synthetic_fitted_split_adapter",
                "model_sha256": hashlib.sha256(registry_id.encode("utf-8")).hexdigest(),
            }
            candidate["source_seed"] = 20261207
            candidate["eligible"] = registry_id != "R09-A03"
            if registry_id == "R09-A02":
                candidate["shuffled_control_registry_id"] = "R09-A03"
            if registry_id == "R09-C04":
                candidate["supported_classes_by_pair"] = {
                    fold: {"synthetic": list(range(9))} for fold in range(5)
                }
            candidates.append(candidate)

        empty = dev.iloc[:0].copy()
        datasets = {"dev": dev, "p1": empty, "p2": empty}
        observed: list[dict[str, Any]] = []
        original_panel = track_d_convergence.run_g_r09_panel

        def candidate_signature(bundle: Mapping[str, Any]) -> dict[str, Any]:
            return {
                "registry_id": bundle["registry_id"],
                "fit_artifacts": bundle["fit_artifacts"],
                "provenance_dag_sha256": run._sha256_json(bundle["provenance_dag"]),
                "inner": {
                    str(fold): {
                        "ids": list(value["ids"]),
                        "labels": np.asarray(value["labels"]).tolist(),
                        "logits_sha256": hashlib.sha256(np.asarray(value["logits"], dtype=np.float64).tobytes()).hexdigest(),
                    }
                    for fold, value in bundle["inner"].items()
                },
                "outer": {
                    str(fold): {
                        "ids": list(value["ids"]),
                        "labels": np.asarray(value["labels"]).tolist(),
                        "logits_sha256": hashlib.sha256(np.asarray(value["logits"], dtype=np.float64).tobytes()).hexdigest(),
                    }
                    for fold, value in bundle["outer"].items()
                },
            }

        def panel_spy(bundle_list: list[dict[str, Any]], *args: Any, **kwargs: Any) -> dict[str, Any]:
            by_id = {str(bundle["registry_id"]): bundle for bundle in bundle_list}
            a02 = by_id["R09-A02"]
            self.assertEqual(a02["shuffled_control_registry_id"], "R09-A03")
            self.assertIn("R09-A03", by_id)
            self.assertNotIn("R09-A06", by_id)
            self.assertNotIn("R09-C05", by_id)
            observed.append({key: candidate_signature(by_id[key]) for key in sorted(by_id)})
            return original_panel(bundle_list, *args, **kwargs)

        def stage_handler(track: str) -> Any:
            matching = [bundle for bundle in candidates if bundle["track"] == track]
            return lambda _context: {"status": "COMPLETE", "g_candidate_bundles": matching}

        def g_handler(context: dict) -> dict:
            context["datasets"] = datasets
            context["track_d"] = track_d_convergence
            return run._production_stage("g_r09", context)

        handlers = {
            "track_a": stage_handler("A"),
            "track_c": stage_handler("C"),
            "track_d": stage_handler("D"),
            "g_r09": g_handler,
        }

        with tempfile.TemporaryDirectory() as temporary:
            roots = [pathlib.Path(temporary) / "fresh", pathlib.Path(temporary) / "resumed"]
            for root in roots:
                (root / "runs/NTL-R09").mkdir(parents=True)
                (root / "research/NTL-R09").mkdir(parents=True)
            with mock.patch.object(track_d_convergence, "run_g_r09_panel", side_effect=panel_spy):
                fresh = run.run_pipeline(
                    project_dir=roots[0], stages="track_c,track_a,track_d,g_r09",
                    stage_handlers=handlers, registry={}, cache_digests={"frozen-cache": "synthetic"},
                )
                run.run_pipeline(
                    project_dir=roots[1], stages="track_c,track_a,track_d",
                    stage_handlers={key: value for key, value in handlers.items() if key != "g_r09"},
                    registry={}, cache_digests={"frozen-cache": "synthetic"},
                )
                resumed = run.run_pipeline(
                    project_dir=roots[1], stages="track_c,track_a,track_d,g_r09", stage_handlers={"g_r09": g_handler},
                    registry={}, cache_digests={"frozen-cache": "synthetic"}, skip_completed=True,
                )
            self.assertEqual(len(observed), 2)
            self.assertEqual(observed[0], observed[1])
            for result in (fresh, resumed):
                record = next(item for item in result["stage_records"] if item["stage"] == "g_r09")
                self.assertEqual(record["status"], "COMPLETE")
                self.assertTrue(record["provenance_dag_verified"])
                self.assertEqual(record["panel_name"], "G_r09_3voter")
                self.assertNotIn("G_r09_raw", result["predictors"])
                self.assertIn("G_r09_3voter_raw", result["predictors"])
                self.assertIn("G_r09_3voter_temp", result["predictors"])
            self.assertEqual(
                [item["stage"] for item in resumed["stage_records"]],
                ["track_c", "track_d", "track_a", "g_r09"],
            )
            self.assertTrue(all(item["resumed"] for item in resumed["stage_records"][:3]))
            for suffix in ("raw", "temp"):
                columns = [f"prob_{index}" for index in range(18)]
                np.testing.assert_array_equal(
                    fresh["predictors"][f"G_r09_3voter_{suffix}"][columns].to_numpy(),
                    resumed["predictors"][f"G_r09_3voter_{suffix}"][columns].to_numpy(),
                )
            g_manifest = json.loads(
                (fresh["attempt_dir"] / "stages/g_r09/stage_manifest.json").read_text(encoding="utf-8"),
            )
            graph_record = next(
                item for item in g_manifest["artifacts"] if item["name"] == "g_r09_provenance_dag"
            )
            self.assertEqual(graph_record["role"], "r09_manifest_json")
            graph_doc = contracts.load_validated_json(
                graph_record["path"], "r09_manifest_json", project_root=roots[0],
                expected_sha256=graph_record["sha256"],
            )
            self.assertTrue(graph_doc["payload"]["provenance_dag_verified"])
            for stage in ("track_a", "track_c", "track_d"):
                stage_manifest = json.loads(
                    (fresh["attempt_dir"] / f"stages/{stage}/stage_manifest.json").read_text(encoding="utf-8"),
                )
                names = {item["name"] for item in stage_manifest["artifacts"]}
                self.assertTrue(any(name.startswith("g_candidate_bundle_") for name in names))
                self.assertTrue(any(name.startswith("g_candidate_arrays_") for name in names))

    def test_track_d_fit_timer_resets_for_each_base_fit(self) -> None:
        import time

        class FakeTrackD:
            @staticmethod
            def _fit_r08_split(*, stop_check: Any = None) -> None:
                stop_check()
                time.sleep(0.04)
                stop_check()

            def _fit_default_arms(self) -> None:
                for _ in range(2):
                    self._fit_r08_split(stop_check=lambda: None)

            def run_track_d_convergence(self) -> str:
                self._fit_default_arms()
                return "finished two separate fits"

        fake = FakeTrackD()
        result = run._run_track_d_with_per_fit_cap(fake, max_fit_seconds=0.06, run_kwargs={})
        self.assertEqual(result, "finished two separate fits")

    def test_track_d_numpy_dag_is_sanitized_committed_and_reverified(self) -> None:
        from tests.test_r09_d_convergence import _callback_fit_dag
        from whatsllm.experiments.r09 import track_d_convergence

        rows = []
        for fold in range(5):
            for within_fold in range(2):
                class_index = (fold * 2 + within_fold) % 18
                rows.append({
                    "id": f"synthetic-{fold}-{within_fold}",
                    "prompt_id": f"prompt-{fold}-{within_fold}",
                    "model": contracts.LABELS[class_index],
                    "fold": fold,
                })
        dev = pd.DataFrame(rows).sort_values("id", kind="mergesort").reset_index(drop=True)
        cache_rows = dev.copy()
        cache_rows["prompt_key"] = cache_rows["prompt_id"].astype(str)
        cache_rows["source_group"] = "official"
        cache_rows["row_pool"] = "official"
        labels = cache_rows["model"].astype(str).to_numpy()
        prompts = cache_rows["prompt_key"].astype(str).to_numpy()
        roles = np.full(len(cache_rows), "official", dtype=object)
        folds = cache_rows["fold"].to_numpy(dtype=np.int64)
        ids = cache_rows["id"].astype(str).to_numpy()

        def synthetic_fit(**kwargs: Any) -> dict[str, Any]:
            split = kwargs.get("pair") if kwargs.get("pair") is not None else kwargs.get("outer_fold")
            identity = f"{kwargs['arm']}:{kwargs['seed']}:{kwargs['code']}:{split}"
            shared_identity = f"{kwargs['seed']}:{kwargs['code']}:{split}"
            digest = lambda suffix: hashlib.sha256(f"{identity}:{suffix}".encode()).hexdigest()
            artifacts = {
                "producer": "synthetic_track_d_fitter",
                "carrier_sha256": hashlib.sha256(f"{shared_identity}:carrier".encode()).hexdigest(),
                "gates_sha256": digest("gates"),
                "mlp_sha256": digest("mlp"),
                "model_sha256": digest("model"),
            }
            if str(kwargs["arm"]) in {"R09-D03", "R09-D04", track_d_convergence.NO14B_ARM}:
                roster = "3b" if str(kwargs["arm"]) == track_d_convergence.NO14B_ARM else "4b"
                artifacts["nap_operator_sha256"] = hashlib.sha256(
                    f"{shared_identity}:nap:{roster}".encode(),
                ).hexdigest()
            logits = np.full((int(kwargs["score_count"]), 18), -0.5, dtype=np.float32)
            logits[:, 0] = 1.0
            return {
                "logits": logits,
                "fit_artifacts": artifacts,
                "fit_provenance_dag": _callback_fit_dag(kwargs, artifacts),
            }

        cv_result = track_d_convergence.run_track_d_convergence(
            {}, labels, prompts, roles, roles, folds, ids, fit_fn=synthetic_fit,
            strict_frozen_counts=False, run_no14b=True,
        )
        voter = "R09-D04_s20261207"
        raw_graph = cv_result["provenance_dag_by_voter"][voter]
        self.assertTrue(any(
            isinstance(node["metadata"].get("logits"), np.ndarray)
            for node in raw_graph["nodes"] if node["scope_kind"] == "directed_inner_slice"
        ))
        empty = dev.iloc[:0].copy()
        datasets = {"dev": dev, "p1": empty, "p2": empty}

        def track_d_handler(context: dict) -> dict:
            context["track_d"] = track_d_convergence
            context["cache"] = {"arrays": {}}
            context["cache_rows"] = cache_rows
            with mock.patch.object(track_d_convergence, "run_track_d_convergence", return_value=cv_result):
                return run._production_stage("track_d", context)

        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            result = run.run_pipeline(
                project_dir=root, stages="track_d", stage_handlers={"track_d": track_d_handler},
                registry={}, cache_digests={"frozen-cache": "synthetic"}, reference_data=datasets,
                archive={},
            )
            self.assertEqual(result["stage_records"][0]["status"], "COMPLETE")
            manifest_path = result["attempt_dir"] / "stages/track_d/stage_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            record = next(
                item for item in manifest["artifacts"]
                if item["name"] == f"track_d_voter_dag_{voter}"
            )
            persisted = contracts.load_validated_json(
                record["path"], "r09_manifest_json", project_root=root,
                expected_sha256=record["sha256"],
            )["payload"]
            self.assertFalse(any(
                "logits" in node["metadata"]
                for node in persisted["nodes"] if node["scope_kind"] == "directed_inner_slice"
            ))
            self.assertTrue(all(
                len(node["metadata"]["logits_sha256"]) == 64
                for node in persisted["nodes"] if node["scope_kind"] == "directed_inner_slice"
            ))
            fold_ids = {
                fold: dev.loc[dev["fold"].eq(fold), "id"].astype(str).tolist()
                for fold in range(5)
            }
            self.assertTrue(track_d_convergence.verify_r09_provenance_dag(
                persisted, fold_ids, voters=(voter,),
            ))

    def test_track_a_dict_dags_and_a06_overlay_complete_g_eval_pipeline(self) -> None:
        from tests.test_r09_d_convergence import _candidate_bundle, _complete_test_dag
        from whatsllm.experiments.r09 import track_a_dynamics, track_d_convergence

        reference = make_reference()
        fold_ids = {
            fold: reference.loc[reference["fold"].eq(fold), "id"].astype(str).sort_values(kind="mergesort").tolist()
            for fold in range(5)
        }
        fold_by_id = {row_id: fold for fold, ids in fold_ids.items() for row_id in ids}
        labels_by_id = {
            str(row.id): int(contracts.LABEL_TO_IDX[str(row.model)])
            for row in reference.loc[:, ["id", "model"]].itertuples(index=False)
        }

        def logits_for(ids: list[str]) -> np.ndarray:
            labels = np.asarray([labels_by_id[row_id] for row_id in ids], dtype=np.int64)
            values = np.full((len(ids), 18), -0.25, dtype=np.float64)
            values[np.arange(len(ids)), labels] = 1.0
            return values

        def probabilities_for(logits: np.ndarray) -> np.ndarray:
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            probabilities = np.exp(shifted)
            return probabilities / probabilities.sum(axis=1, keepdims=True, dtype=np.float64)

        outer_fits: dict[str, dict[int, dict[str, Any]]] = {}
        pair_fits: dict[str, dict[tuple[int, int], dict[str, Any]]] = {}
        split_fits: dict[str, dict[tuple[int, ...], dict[str, Any]]] = {}
        for arm in ("A02", "A03", "A04", "A05"):
            registry_id = f"R09-{arm}"
            full_graph = _complete_test_dag(fold_ids, voter=registry_id, labels_by_id=labels_by_id).to_dict()
            split_fits[arm] = {}

            def split_result(excluded: tuple[int, ...], ids: list[str]) -> dict[str, Any]:
                graph = {
                    "schema_version": full_graph["schema_version"],
                    "nodes": [node for node in full_graph["nodes"] if tuple(node["excluded_folds"]) == excluded],
                    "directed_slices": [
                        item for item in full_graph["directed_slices"]
                        if tuple(sorted((int(item["outer_fold"]), int(item["target_fold"])))) == excluded
                    ],
                }
                logits = logits_for(ids)
                fit_artifacts = {
                    "producer": f"synthetic_track_a_{arm}",
                    "model_sha256": hashlib.sha256(f"{registry_id}:{excluded}".encode()).hexdigest(),
                }
                result = {
                    "provenance_dag": graph,
                    "fit_artifacts": fit_artifacts,
                    "val_ids": ids,
                    "y_true": np.asarray([labels_by_id[row_id] for row_id in ids], dtype=np.int64),
                    "logits": logits,
                    "probabilities": probabilities_for(logits),
                }
                split_fits[arm][excluded] = result
                return result

            outer_fits[arm] = {
                fold: split_result((fold,), list(fold_ids[fold])) for fold in range(5)
            }
            pair_fits[arm] = {}
            for low in range(5):
                for high in range(low + 1, 5):
                    pair = (low, high)
                    ids = sorted([*fold_ids[low], *fold_ids[high]])
                    pair_fits[arm][pair] = split_result(pair, ids)

        # Track A's fitter emits this JSON-ready mapping shape; the builder also
        # accepts the in-memory ProvenanceDAG form for callers that still use it.
        graph_object = track_d_convergence.ProvenanceDAG()
        graph_object.nodes.append({"object_node": True})
        graph_object.directed_slices.append({"object_slice": True})
        self.assertEqual(run._dag_parts(graph_object), ([{"object_node": True}], [{"object_slice": True}]))

        a_candidates = run._build_track_a_g_candidate_bundles(
            outer_fits, pair_fits, fold_by_id=fold_by_id, seed=20261207, track_d=track_d_convergence,
        )
        self.assertEqual(len(a_candidates), 4)
        for candidate in a_candidates:
            self.assertTrue(track_d_convergence.verify_r09_provenance_dag(
                candidate["provenance_dag"], fold_ids, voters=(candidate["provenance_voter"],),
            ))

        def pinned_probabilities(correct_rows: int) -> np.ndarray:
            labels = np.asarray([labels_by_id[row_id] for row_id in reference["id"].astype(str)], dtype=np.int64)
            predicted = labels.copy()
            predicted[correct_rows:] = (predicted[correct_rows:] + 1) % 18
            values = np.full((len(reference), 18), 0.1 / 17.0, dtype=np.float64)
            values[np.arange(len(reference)), predicted] = 0.9
            return values

        b8_probabilities = pinned_probabilities(384)
        row07_probabilities = pinned_probabilities(377)
        b8_voters = np.repeat(b8_probabilities[:, None, :], 8, axis=1)
        archive = {
            "dev": reference,
            "probabilities": {"B8": b8_probabilities, "Row07": row07_probabilities},
            "b8_voter_probs": b8_voters,
        }
        empty_external = reference.iloc[:0].copy()
        datasets = {"dev": reference, "p1": empty_external, "p2": empty_external}
        cache_rows = reference.copy()
        cache_rows["label"] = cache_rows["model"].astype(str)
        cache_rows["source_group"] = "official"
        cache_rows["row_pool"] = "official"
        loaded_records = [{"doc_id": row_id} for row_id in reference["id"].astype(str)]

        def fake_fit_predict(
            _train: Any, validation: pd.DataFrame, _trajectory_cache: Any, *, arm: str,
            seed: int, b8_probabilities: Any = None, **kwargs: Any,
        ) -> dict[str, Any]:
            excluded = tuple(sorted(map(int, kwargs.get("_provenance_excluded_folds", ()))))
            if seed == 20261207 and arm in split_fits and excluded:
                return split_fits[arm][excluded]
            ids = validation["id"].astype(str).sort_values(kind="mergesort").tolist()
            logits = logits_for(ids)
            result: dict[str, Any] = {
                "val_ids": ids,
                "y_true": np.asarray([labels_by_id[row_id] for row_id in ids], dtype=np.int64),
                "logits": logits,
                "probabilities": probabilities_for(logits),
            }
            if arm == "A06" and b8_probabilities is not None:
                for suffix, score_key in (
                    ("", "logits"), ("tail_disabled", "logits"), ("edge_permuted", "logits"),
                ):
                    overlay_logits, overlay_probabilities = track_a_dynamics.overlay_a06_with_b8(
                        np.asarray(b8_probabilities, dtype=np.float64), result[score_key],
                    )
                    result[f"{suffix + '_' if suffix else ''}overlay_logits"] = overlay_logits
                    result[f"{suffix + '_' if suffix else ''}overlay_probabilities"] = overlay_probabilities
                result["tail_disabled_logits"] = logits.copy()
                result["edge_permuted_logits"] = logits.copy()
            return result

        def track_a_handler(context: dict[str, Any]) -> dict[str, Any]:
            context.update({
                "track_a": track_a_dynamics,
                "track_d": track_d_convergence,
                "cache": {"arrays": {}},
                "cache_rows": cache_rows.copy(),
                "trajectory_caches": {
                    "qwen3-1.7b-base": {"status": "COMPLETE", "loaded": {"records": loaded_records}},
                },
            })
            with mock.patch.object(track_a_dynamics, "fit_predict_track_a_split", side_effect=fake_fit_predict):
                return run._production_stage("track_a", context)

        c_candidate = _candidate_bundle("R09-C02", "C", fold_ids, labels_by_id)
        d_candidate = _candidate_bundle("R09-D03", "D", fold_ids, labels_by_id)
        for candidate in (c_candidate, d_candidate):
            candidate["provenance_voter"] = candidate["registry_id"]
            candidate["fit_artifacts"] = {
                "producer": "synthetic_fitted_split_adapter",
                "model_sha256": hashlib.sha256(str(candidate["registry_id"]).encode()).hexdigest(),
            }
            candidate["source_seed"] = 20261207

        def g_handler(context: dict[str, Any]) -> dict[str, Any]:
            context["track_d"] = track_d_convergence
            context["g_candidate_bundles"] = [*a_candidates, c_candidate, d_candidate]
            return run._production_stage("g_r09", context)

        def eval_handler(context: dict[str, Any]) -> dict[str, Any]:
            context["evaluate"] = evaluate
            return run._production_stage("eval", context)

        with tempfile.TemporaryDirectory() as temporary:
            result = run.run_pipeline(
                project_dir=pathlib.Path(temporary), stages="track_a,g_r09,eval",
                stage_handlers={"track_a": track_a_handler, "g_r09": g_handler, "eval": eval_handler},
                registry={"frozen_base_configs": [{"config_id": "R09-A06", "b8_overlay": True}]},
                cache_digests={"frozen-cache": "synthetic"}, reference_data=datasets, archive=archive,
            )

        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual([record["stage"] for record in result["stage_records"]], ["track_a", "g_r09", "eval"])
        self.assertTrue(all(record["status"] == "COMPLETE" for record in result["stage_records"]))
        stats = result["evaluation"]["stats"]
        expected_overlays = {
            f"R09-A06{readout}__B8_overlay@seed-{seed}"
            for seed in (20261207, 20261208)
            for readout in ("", "_tail_disabled", "_edge_permuted")
        }
        observed_overlays = {name for name in stats if "__B8_overlay" in name}
        self.assertEqual(observed_overlays, expected_overlays)
        self.assertTrue(all(stats[name].complete for name in expected_overlays))
        artifact_names = [str(item["name"]) for item in result["run_manifest"]["oof_artifacts"]]
        self.assertEqual(len(artifact_names), len(set(artifact_names)), "duplicate predictor artifact names")

    def test_fold_varying_g_loo_tracks_publish_900_rows_and_eval_mechanisms(self) -> None:
        from tests.test_r09_d_convergence import _candidate_bundle
        from whatsllm.experiments.r09 import track_d_convergence

        reference = make_reference()
        fold_ids = {
            fold: reference.loc[reference["fold"].eq(fold), "id"].astype(str).tolist()
            for fold in range(5)
        }
        fold_by_id = {
            str(row.id): int(row.fold)
            for row in reference.loc[:, ["id", "fold"]].itertuples(index=False)
        }
        labels_by_id = {
            str(row.id): int(contracts.LABEL_TO_IDX[str(row.model)])
            for row in reference.loc[:, ["id", "model"]].itertuples(index=False)
        }
        candidate_specs = (
            ("R09-A02", "A", False), ("R09-A03", "A", True),
            ("R09-A04", "A", False), ("R09-A05", "A", True),
            ("R09-C02", "C", False), ("R09-C04", "C", True),
            ("R09-D03", "D", False), ("R09-D04", "D", False),
        )
        candidates = []

        def set_inner_error_folds(candidate: dict[str, Any], error_folds: set[int]) -> None:
            registry_id = str(candidate["registry_id"])
            for outer_fold, bundle in candidate["inner"].items():
                ids = [str(value) for value in bundle["ids"]]
                labels = np.asarray(bundle["labels"], dtype=np.int64)
                predicted = labels.copy()
                errors = np.asarray([fold_by_id[row_id] in error_folds for row_id in ids], dtype=bool)
                predicted[errors] = (predicted[errors] + 1) % 18
                logits = np.full((len(ids), 18), -0.25, dtype=np.float64)
                logits[np.arange(len(ids)), predicted] = 1.0
                bundle["logits"] = logits
            graph = candidate["provenance_dag"].to_dict()
            for node in graph["nodes"]:
                if (node["voter"] != registry_id or node["scope_kind"] != "directed_inner_slice"):
                    continue
                outer_fold = int(node["metadata"]["outer_fold"])
                bundle = candidate["inner"][outer_fold]
                positions = {str(row_id): index for index, row_id in enumerate(bundle["ids"])}
                ordered = np.stack([
                    np.asarray(bundle["logits"], dtype=np.float64)[positions[str(row_id)]]
                    for row_id in node["pred_ids"]
                ])
                node["metadata"]["logits"] = ordered
                node["metadata"]["logits_sha256"] = track_d_convergence.nested.canonical_logits_sha256(ordered)
            candidate["provenance_dag"] = graph

        for registry_id, track, wrong in candidate_specs:
            candidate = _candidate_bundle(registry_id, track, fold_ids, labels_by_id, wrong=wrong)
            candidate["provenance_voter"] = registry_id
            candidate["fit_artifacts"] = {
                "producer": "synthetic_fitted_split_adapter",
                "model_sha256": hashlib.sha256(registry_id.encode()).hexdigest(),
            }
            candidate["source_seed"] = 20261207
            candidate["eligible"] = registry_id != "R09-A03"
            if registry_id == "R09-A02":
                candidate["shuffled_control_registry_id"] = "R09-A03"
                set_inner_error_folds(candidate, {0, 1})
            elif registry_id == "R09-A04":
                set_inner_error_folds(candidate, {2, 3})
            if registry_id == "R09-C04":
                candidate["supported_classes_by_pair"] = {
                    fold: {"synthetic": list(range(9))} for fold in range(5)
                }
            candidates.append(candidate)

        empty = reference.iloc[:0].copy()
        datasets = {"dev": reference, "p1": empty, "p2": empty}

        def g_handler(context: dict) -> dict:
            context["track_d"] = track_d_convergence
            context["g_candidate_bundles"] = candidates
            return run._production_stage("g_r09", context)

        def eval_handler(context: dict) -> dict:
            context["evaluate"] = evaluate
            return run._production_stage("eval", context)

        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            result = run.run_pipeline(
                project_dir=root, stages="g_r09,eval",
                stage_handlers={"g_r09": g_handler, "eval": eval_handler},
                registry={}, cache_digests={"frozen-cache": "synthetic"},
                reference_data=datasets, archive={},
            )
            self.assertEqual(result["status"], "COMPLETE")
            self.assertEqual(result["stage_records"][-1]["status"], "COMPLETE")
            selected_record = next(
                item for item in result["stage_records"] if item["stage"] == "g_r09"
            )
            self.assertEqual(selected_record["panel_name"], "G_r09_3voter")
            for track in ("A", "C", "D"):
                name = f"G_r09_3voter_temp__LOO_track_{track}"
                frame = result["predictors"][name]
                self.assertEqual(len(frame), 900, name)
                self.assertEqual(frame["id"].nunique(), 900, name)

            g_manifest = json.loads(
                (result["attempt_dir"] / "stages/g_r09/stage_manifest.json").read_text(),
            )
            graph_record = next(
                item for item in g_manifest["artifacts"] if item["name"] == "g_r09_provenance_dag"
            )
            graph_doc = contracts.load_validated_json(
                graph_record["path"], "r09_manifest_json", project_root=root,
                expected_sha256=graph_record["sha256"],
            )["payload"]
            self.assertTrue(graph_doc["provenance_dag_verified"])
            selected_a = {
                values["registry_ids"][0]
                for values in graph_doc["selected_arms_by_fold"].values()
            }
            self.assertEqual(selected_a, {"R09-A02", "R09-A04"})

            aggregate_dir = root / "research/NTL-R09/aggregates" / result["attempt_dir"].name
            mechanism_doc = json.loads((aggregate_dir / "mechanism_ablation.json").read_text())
            mechanisms = mechanism_doc["mechanisms"]["mechanisms"]
            for track in ("A", "C", "D"):
                self.assertIn(f"G_r09_3voter_leave_one_out_track_{track}", mechanisms)

    def test_timeout_is_recorded_and_cap_refused_stage_is_not_skipped(self) -> None:
        calls = {"track_d": 0, "eval": 0}

        def timeout_handler(_context: dict) -> dict:
            calls["track_d"] += 1
            raise TimeoutError("synthetic safe-boundary timeout")

        def eval_handler(_context: dict) -> dict:
            calls["eval"] += 1
            return {"status": "COMPLETE"}

        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            first = run.run_pipeline(
                project_dir=root, stages="track_d,eval",
                stage_handlers={"track_d": timeout_handler, "eval": eval_handler},
                registry={}, cache_digests={"frozen-cache": "synthetic"},
            )
            first_d = next(item for item in first["stage_records"] if item["stage"] == "track_d")
            first_eval = next(item for item in first["stage_records"] if item["stage"] == "eval")
            self.assertEqual(first_d["status"], "CAP_REFUSED")
            self.assertEqual(first_d["reason_code"], "STAGE_TIMEOUT")
            self.assertEqual(first_eval["status"], "COMPLETE")
            self.assertEqual(calls, {"track_d": 1, "eval": 1})

            def retry_handler(_context: dict) -> dict:
                calls["track_d"] += 1
                return {"status": "COMPLETE"}

            resumed = run.run_pipeline(
                project_dir=root, stages="track_d", stage_handlers={"track_d": retry_handler},
                registry={}, cache_digests={"frozen-cache": "synthetic"}, skip_completed=True,
            )
            retry = resumed["stage_records"][0]
            self.assertEqual(retry["status"], "COMPLETE")
            self.assertFalse(retry["resumed"])
            self.assertEqual(calls["track_d"], 2)

    def test_stage_inventory_records_each_manifest_digest(self) -> None:
        reference = make_reference()
        probabilities = clean_probabilities(reference)
        oof = reference[["id", "prompt_id", "fold"]].copy()
        for index in range(18):
            oof[f"prob_{index}"] = probabilities[:, index]

        def handler(name: str) -> Any:
            return lambda _context: {"status": "COMPLETE", "oof_outputs": {name: oof}}

        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary).resolve()
            result = run.run_pipeline(
                project_dir=root, stages="track_a,track_c",
                stage_handlers={"track_a": handler("A_oof"), "track_c": handler("C_oof")},
                registry={}, cache_digests={"frozen-cache": "synthetic"},
            )
            inventory = run.discover_verified_oof_inventory(
                root, root / "runs/NTL-R09", contracts_module=contracts,
            )
            self.assertEqual(len(inventory["stage_manifests"]), 2)
            observed = []
            for record in inventory["stage_manifests"]:
                manifest_path = root / record["path"]
                actual = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
                self.assertEqual(record["sha256"], actual)
                observed.append(actual)
            self.assertEqual(len(set(observed)), 2)

    def test_registry_default_explicit_path_and_standalone_eval(self) -> None:
        frozen, frozen_sha = contracts.load_r09_registry(project_root=PROJECT_ROOT)
        self.assertEqual(len(frozen["frozen_base_configs"]), 18)
        direct = evaluate.evaluate_r09_run(
            {}, project_root=PROJECT_ROOT, reference=make_reference(), expected_n=900,
            archived_replay={},
        )
        self.assertEqual(direct["registry_sha256"], frozen_sha)

        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            research = root / "research/NTL-R09"
            research.mkdir(parents=True)
            (root / "runs/NTL-R09").mkdir(parents=True)
            (research / "R09_DESIGN_MEMO.md").write_bytes(
                (PROJECT_ROOT / "research/NTL-R09/R09_DESIGN_MEMO.md").read_bytes(),
            )
            registry_path = research / "EXPERIMENT_REGISTRY.json"
            registry_path.write_bytes((PROJECT_ROOT / "research/NTL-R09/EXPERIMENT_REGISTRY.json").read_bytes())
            custom_path = research / "custom_registry.json"
            custom_path.write_bytes(registry_path.read_bytes())
            observed: list[int] = []

            def eval_handler(context: dict) -> dict:
                count = len(context["registry"]["frozen_base_configs"])
                observed.append(count)
                return {"status": "COMPLETE", "complete_predictor_count": 0}

            default_eval = run.run_pipeline(
                project_dir=root, stages="eval", stage_handlers={"eval": eval_handler},
                cache_digests={"frozen-cache": "synthetic"},
            )
            explicit_eval = run.run_pipeline(
                project_dir=root, stages="eval", stage_handlers={"eval": eval_handler},
                registry_path="research/NTL-R09/custom_registry.json",
                cache_digests={"frozen-cache": "synthetic"},
            )
            self.assertEqual(default_eval["status"], "COMPLETE")
            self.assertEqual(explicit_eval["status"], "COMPLETE")
            self.assertEqual(observed, [18, 18])
            self.assertEqual(run.build_parser().parse_args([]).registry, "research/NTL-R09/EXPERIMENT_REGISTRY.json")

    def test_modernbert_l100_lookup_is_id_aligned_and_normalized(self) -> None:
        cache_rows = pd.DataFrame({"id": ["cache-a", "cache-b"]})
        values = np.zeros((2, 9216), dtype=np.float32)
        values[0, 6144:7168] = 3.0
        values[1, 6144:7168] = 4.0
        lookup = run._modernbert_l100_lookup({"modernbert-large": values}, cache_rows)
        self.assertEqual(set(lookup), {"cache-a", "cache-b"})
        self.assertAlmostEqual(float(np.linalg.norm(lookup["cache-a"])), 1.0)
        self.assertAlmostEqual(float(np.linalg.norm(lookup["cache-b"])), 1.0)
        embedding_fn = run._embedding_lookup_fn(lookup)
        np.testing.assert_array_equal(embedding_fn({"reference_id": "cache-a"}), lookup["cache-a"])
        np.testing.assert_array_equal(embedding_fn({"target_id": "cache-b"}), lookup["cache-b"])

    def test_missing_primary_snapshot_skips_and_uses_available_secondary(self) -> None:
        class FakeTrackA:
            def __init__(self) -> None:
                self.extracted: list[str] = []

            def load_reference_trajectory_cache(self, cache_path: pathlib.Path, manifest_path: pathlib.Path, **_kwargs: Any) -> dict[str, Any]:
                if not cache_path.exists() or not manifest_path.exists():
                    raise FileNotFoundError("synthetic cache is not present")
                return {"records": [], "manifest": {"cache_sha256": "a" * 64}}

            def extract_reference_trajectory_cache(self, _model_path: pathlib.Path, _rows: pd.DataFrame,
                                                   cache_root: pathlib.Path, *, evaluator_name: str, **_kwargs: Any) -> dict[str, Any]:
                self.extracted.append(evaluator_name)
                cache_root.mkdir(parents=True, exist_ok=True)
                cache_path = cache_root / "synthetic.npz"
                manifest_path = cache_root / "synthetic.json"
                cache_path.write_bytes(b"synthetic-cache")
                manifest_path.write_text("{}", encoding="utf-8")
                return {"cache_path": cache_path, "manifest_path": manifest_path, "cache_sha256": "a" * 64}

        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            (root / "runs/NTL-R09").mkdir(parents=True)
            smollm_dir = root / "models/SmolLM2-1.7B"
            smollm_dir.mkdir(parents=True)
            dev = make_reference()
            empty = dev.iloc[:0].copy()
            track_a = FakeTrackA()
            context = {
                "contracts": contracts,
                "track_a": track_a,
                "datasets": {"dev": dev, "p1": empty, "p2": empty},
                "models_dir": root / "models",
                "runs_dir": root / "runs/NTL-R09",
                "project_root": root,
                "args": {
                    "evaluators": ("qwen3-1.7b-base", "smollm2-1.7b"),
                    "authorize_qwen_offline": False,
                    "cpu_threads": 1,
                    "force_cpu": True,
                    "max_extract_minutes": 30.0,
                },
            }
            with mock.patch.object(contracts, "select_r09_device", return_value={"device": "cpu"}):
                result = run._production_stage("track_a_extract", context)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertEqual(track_a.extracted, ["smollm2-1.7b"])
            self.assertEqual(result["evaluators"]["qwen3-1.7b-base"], "SKIPPED")
            self.assertEqual(result["evaluators"]["smollm2-1.7b"], "COMPLETE")

    def test_stage_fingerprints_bind_stage_caps_and_ignore_global_oof_for_fits(self) -> None:
        args = {
            "seeds": (20261207, 20261208), "epochs": 45, "pca_dim": 48,
            "evaluators": run.DEFAULT_EVALUATORS, "force_cpu": False,
            "preferred_gpu": 4, "authorize_qwen_offline": False, "cpu_threads": 16,
            "max_extract_minutes": 30.0, "max_fit_minutes": 20.0,
        }
        base = {"cache_digests": {"frozen": "a"}, "split_sha256": "b", "registry_sha256": "c", "evaluator_version": "d"}
        pilot_a = run._stage_bindings("track_b_pilot", base=base, args=args, models_dir=pathlib.Path("/models"), oof_inventory_sha256="x")
        changed_extract = {**args, "max_extract_minutes": 25.0}
        pilot_b = run._stage_bindings("track_b_pilot", base=base, args=changed_extract, models_dir=pathlib.Path("/models"), oof_inventory_sha256="x")
        self.assertNotEqual(pilot_a["stage_recipe_sha256"], pilot_b["stage_recipe_sha256"])
        fit_a = run._stage_bindings("track_a", base=base, args=args, models_dir=pathlib.Path("/models"), oof_inventory_sha256="x")
        fit_b = run._stage_bindings("track_a", base=base, args=args, models_dir=pathlib.Path("/models"), oof_inventory_sha256="y")
        self.assertEqual(fit_a, fit_b)

    def test_track_b_model_load_contention_is_a_nonfatal_stage_status(self) -> None:
        error = contracts.ComputeContentionError({"gpu_id": 4, "reason": "foreign process"})
        context = {"contracts": contracts, "args": {}, "predictors": {}}
        with mock.patch.object(run, "_load_b_scorer", side_effect=error):
            pilot = run._production_stage("track_b_pilot", context)
        self.assertEqual(pilot["status"], "PILOT_STOPPED")
        self.assertFalse(context["track_b_pilot_result"]["passed"])

        context["track_b_pilot_result"] = {"status": "PILOT_PASSED", "passed": True}
        with mock.patch.object(run, "_load_b_scorer", side_effect=error):
            cv = run._production_stage("track_b", context)
        self.assertEqual(cv["status"], "CAP_REFUSED")
        self.assertEqual(cv["reason_code"], "GPU_CONTENTION")

    def test_track_d_receives_archived_b8_members_and_ids_without_cache_reindexing(self) -> None:
        from whatsllm.experiments.r09 import track_d_convergence

        dev = make_reference()
        ids = dev["id"].astype(str).tolist()
        b8_members = np.full((8, 900, 18), 1.0 / 18.0, dtype=np.float64)
        one_bundle = {
            "ids": [ids[0]], "logits": np.zeros((1, 18), dtype=np.float64),
            "labels": [str(dev.loc[0, "model"])], "directed_slices": [],
        }
        result_payload = {
            "outer": {seed: {fold: {} for fold in range(5)} for seed in (20261207, 20261208)},
            "inner": {seed: {0: {"R09-D04": one_bundle}} for seed in (20261207, 20261208)},
            "oof_dataframes_by_seed": {20261207: {}, 20261208: {}},
            "provenance_dag_by_voter": {},
        }
        captured: dict[str, Any] = {}

        def fake_track_d(*_args: Any, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return result_payload

        track_rows = dev.copy()
        track_rows["prompt_key"] = track_rows["prompt_id"]
        track_rows["source_group"] = "synthetic"
        track_rows["row_pool"] = "frozen"
        context = {
            "contracts": contracts,
            "track_d": track_d_convergence,
            "datasets": {"dev": dev},
            "cache": {"arrays": {}},
            "cache_rows": track_rows,
            "archive": {"dev": dev.copy(), "b8_voter_probs": b8_members},
            "args": {"cpu_threads": 1, "max_total_hours": 1.0, "max_fit_minutes": 20.0, "epochs": 45},
            "predictors": {},
            "project_root": PROJECT_ROOT,
            "started_monotonic": run.time.monotonic(),
        }
        with mock.patch.object(track_d_convergence, "run_track_d_convergence", side_effect=fake_track_d):
            stage_result = run._production_stage("track_d", context)
        self.assertEqual(stage_result["status"], "COMPLETE")
        np.testing.assert_array_equal(captured["b8_member_probabilities"], b8_members)
        self.assertEqual(captured["b8_row_ids"], ids)

    def test_fresh_resume_eval_and_sanitized_manifests(self) -> None:
        reference = make_reference()
        probabilities = clean_probabilities(reference)
        oof = reference[["id", "prompt_id", "model", "fold"]].rename(columns={"model": "y_true"}).copy()
        for index in range(18):
            oof[f"prob_{index}"] = probabilities[:, index]
        calls = {"replay": 0, "track_a": 0, "eval": 0}

        def replay_handler(_context: dict) -> dict:
            calls["replay"] += 1
            return {"status": "COMPLETE"}

        def track_a_handler(_context: dict) -> dict:
            calls["track_a"] += 1
            return {"status": "COMPLETE", "oof_outputs": {"mock_predictor": oof}}

        handlers = {"replay": replay_handler, "track_a": track_a_handler}
        with tempfile.TemporaryDirectory() as temporary:
            root = pathlib.Path(temporary)
            (root / "runs/NTL-R09").mkdir(parents=True)
            (root / "research/NTL-R09").mkdir(parents=True)
            first = run.run_pipeline(
                project_dir=root, stages="replay,track_a", stage_handlers=handlers,
                registry={}, cache_digests={"frozen-cache": "synthetic"}, authorize_qwen_offline=True,
            )
            self.assertEqual(first["status"], "COMPLETE")
            self.assertEqual(calls, {"replay": 1, "track_a": 1, "eval": 0})
            published = first["predictors"]["mock_predictor"]
            for label in contracts.LABELS:
                self.assertIn(f"prob_{label}", published.columns)
            self.assertTrue(published["scope_tag"].eq(contracts.SCOPE_TAG).all())
            self.assertTrue(published["submission_clearance"].eq(contracts.SUBMISSION_CLEARANCE).all())
            stage_manifest = json.loads(
                (first["attempt_dir"] / "stages/track_a/stage_manifest.json").read_text(encoding="utf-8"),
            )
            self.assertTrue(stage_manifest["row_level_oof_emitted"])

            resumed = run.run_pipeline(
                project_dir=root, stages="replay,track_a", stage_handlers=handlers,
                registry={}, cache_digests={"frozen-cache": "synthetic"}, skip_completed=True,
                authorize_qwen_offline=True,
            )
            self.assertEqual(resumed["status"], "COMPLETE")
            self.assertEqual(calls, {"replay": 1, "track_a": 1, "eval": 0})
            self.assertTrue(all(item["resumed"] for item in resumed["stage_records"]))

            def eval_handler(context: dict) -> dict:
                calls["eval"] += 1
                self.assertIn("mock_predictor", context["predictors"])
                inventory = run.discover_verified_oof_inventory(root, context["runs_dir"], contracts_module=context["contracts"])
                self.assertIn("mock_predictor", inventory["predictors"])
                context["evaluation_result"] = {
                    "aggregate_sha256": {"metrics.csv": "a" * 64},
                    "aggregate_paths": {"metrics.csv": "research/NTL-R09/aggregates/mock/metrics.csv"},
                }
                return {"status": "COMPLETE", "aggregate_sha256": context["evaluation_result"]["aggregate_sha256"]}

            standalone = run.run_pipeline(
                project_dir=root, stages="eval", stage_handlers={"eval": eval_handler},
                registry={}, cache_digests={"frozen-cache": "synthetic"},
            )
            self.assertEqual(standalone["status"], "COMPLETE")
            self.assertEqual(calls["eval"], 1)
            bundle = standalone["run_manifest"]["sanitized_bundle_manifest"]
            self.assertEqual(bundle["included_aggregates"], ["metrics.csv"])
            self.assertFalse(bundle["contains_raw_text"])
            self.assertFalse(bundle["contains_row_level_oof_or_labels"])
            self.assertFalse(bundle["contains_secrets"])

            ledger = root / "runs/NTL-R09/resource_ledger.json"
            entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(entries)
            self.assertTrue(all(item["scope_tag"] == contracts.SCOPE_TAG for item in entries))
            self.assertTrue(all(item["submission_clearance"] == contracts.SUBMISSION_CLEARANCE for item in entries))
            self.assertTrue(any(item.get("authorize_qwen_offline") is True for item in entries))

    def test_parser_defaults_and_forbidden_ast_operations(self) -> None:
        args = run.build_parser().parse_args([])
        self.assertEqual(args.stages, ",".join(run.STAGE_ORDER))
        self.assertEqual(args.evaluators, "qwen3-1.7b-base,smollm2-1.7b")
        self.assertFalse(args.authorize_qwen_offline)
        self.assertEqual(args.preferred_gpu, 4)
        self.assertEqual(args.cpu_threads, 16)
        filenames = ("evaluate.py", "run.py", "test_r09_evaluate.py")
        forbidden_names = ("pick" + "le", "job" + "lib", "un" + "link", "re" + "move", "r" + "mtree")
        for filename in filenames:
            path = (
                PROJECT_ROOT / "src/whatsllm/experiments/r09" / filename
                if filename.endswith(".py") and filename != "test_r09_evaluate.py"
                else PROJECT_ROOT / "tests" / filename
            )
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            names = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    names.append(node.id.casefold())
                elif isinstance(node, ast.Attribute):
                    names.append(node.attr.casefold())
                elif isinstance(node, ast.Import):
                    names.extend(alias.name.casefold() for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    names.append(str(node.module or "").casefold())
                    names.extend(alias.name.casefold() for alias in node.names)
            for forbidden in forbidden_names:
                self.assertNotIn(forbidden, names, f"{filename} contains forbidden operation {forbidden}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == "np":
                        options = {item.arg: item.value for item in node.keywords if item.arg is not None}
                        allow_key = "allow_" + "pick" + "le"
                        self.assertIsInstance(options.get(allow_key), ast.Constant)
                        self.assertIs(options[allow_key].value, False)


if __name__ == "__main__":
    unittest.main()
