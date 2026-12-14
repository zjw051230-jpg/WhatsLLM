from __future__ import annotations

import contextlib
import copy
import csv
import hashlib
import io
import json
from fractions import Fraction
import unittest
from pathlib import Path

import numpy as np
import torch

from whatsllm.experiments.d400 import s1_cli
from whatsllm.experiments.d400.s1_registry import (
    EXPECTED_RUNTIME_FIELDS,
    EXPECTED_SCIENTIFIC_SHA256,
    LOCKED_REGISTRY_PATH,
    RegistryError,
    load_locked_registry,
    strict_json_loads,
    verify_runtime_bindings,
    verify_scientific_projection,
)
from whatsllm.experiments.d400.s1_scheduler import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SHA256,
    N_CLASSES,
    POSITIONS_PER_EPOCH,
    POSITIONS_PER_FIT,
    PromptComponent,
    ScheduleError,
    average_two_seed_logits,
    bootstrap_draw_matrix,
    build_epoch_schedule,
    component_order_key,
    continuation_gate,
    mass_contract,
    rank_prompt_ids,
    select_nested_tiers,
    synthetic_metric_preflight,
    verify_weighted_gradient_accumulation,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT_RECEIPT = REPO_ROOT / "research/NTL-D400/S1/S1_SYNTHETIC_PREFLIGHT.json"
RUN_MATRIX = REPO_ROOT / "research/NTL-D400/S1/RUN_MATRIX.csv"


def _row_pools(pool_size: int, *, reuse_official: bool = False):
    official = {
        class_index: tuple(("official", class_index, row) for row in range(40))
        for class_index in range(N_CLASSES)
    }
    if reuse_official:
        replacement = official
    else:
        replacement = {
            class_index: tuple(("external", class_index, row) for row in range(pool_size))
            for class_index in range(N_CLASSES)
        }
    return official, replacement


def _component(index: int, size: int = 2, stratum: str = "all") -> PromptComponent:
    members = tuple(
        hashlib.sha256(f"test-component-{index}-{member}".encode("utf-8")).hexdigest()
        for member in range(size)
    )
    return PromptComponent(members, {stratum: size})


class TestRegistryLock(unittest.TestCase):
    def test_locked_projection_digest_and_null_slots(self):
        registry = load_locked_registry()
        self.assertEqual(verify_scientific_projection(registry), EXPECTED_SCIENTIFIC_SHA256)
        self.assertEqual(tuple(registry["allowed_runtime_fill_fields"]), EXPECTED_RUNTIME_FIELDS)
        self.assertEqual(set(EXPECTED_RUNTIME_FIELDS).intersection(registry), set(EXPECTED_RUNTIME_FIELDS))
        self.assertTrue(all(registry[name] is None for name in EXPECTED_RUNTIME_FIELDS))
        self.assertEqual(registry["current_admitted_complete_prompts_N"], 0)
        self.assertEqual(registry["data_status"], "WAITING_A400")

    def test_projection_tampering_is_rejected(self):
        registry = copy.deepcopy(load_locked_registry())
        registry["budget"]["positions_per_epoch"] += 1
        with self.assertRaises(RegistryError):
            verify_scientific_projection(registry)

    def test_duplicate_keys_and_nonfinite_numbers_are_rejected(self):
        with self.assertRaises(RegistryError):
            strict_json_loads('{"same": 1, "same": 2}')
        with self.assertRaises(RegistryError):
            strict_json_loads('{"value": NaN}')
        with self.assertRaises(RegistryError):
            strict_json_loads('{"value": 1e999}')

    def test_runtime_digest_alone_does_not_authorize_fit(self):
        registry = copy.deepcopy(load_locked_registry())
        digest = "a" * 64
        for name in EXPECTED_RUNTIME_FIELDS[:6]:
            registry[name] = digest
        with self.assertRaisesRegex(RegistryError, "authorization document is missing"):
            verify_runtime_bindings(
                registry,
                authorization_documents={
                    "training": REPO_ROOT / "research/NTL-D400/S1/NOT_CREATED_TRAINING_AUTH.json",
                    "scoring": REPO_ROOT / "research/NTL-D400/S1/NOT_CREATED_SCORING_AUTH.json",
                },
            )

    def test_scoring_requires_all_eight_bindings(self):
        registry = load_locked_registry()
        with self.assertRaisesRegex(RegistryError, "runtime binding is missing or invalid"):
            verify_runtime_bindings(registry, require_scoring=True)


class TestS1ScheduleAndWeights(unittest.TestCase):
    def test_exact_mass_and_schedule_repeats_for_d0_through_d400(self):
        contract = mass_contract()
        self.assertEqual(contract["fixed_weight"], "1/1080")
        self.assertEqual(contract["replacement_weight"], "1/21600")
        self.assertEqual(contract["single_position_ratio"], "20:1")
        self.assertEqual(contract["fixed_mass_per_class"], "1/27")
        self.assertEqual(contract["replacement_mass_per_class"], "1/54")
        self.assertEqual(contract["total_mass_per_class"], "1/18")
        self.assertEqual(contract["positions_per_epoch"], 7920)
        self.assertEqual(contract["positions_per_fit"], 23760)

        for tier_name, pool_size in (("D0", 40), ("D50", 50), ("D100", 100), ("D200", 200), ("D400", 400)):
            official, replacement = _row_pools(pool_size, reuse_official=(pool_size == 40))
            schedule = build_epoch_schedule(
                seed=20261207,
                fold=0,
                epoch=1,
                official_rows_by_class=official,
                replacement_rows_by_class=replacement,
            )
            self.assertEqual(len(schedule), POSITIONS_PER_EPOCH, tier_name)
            self.assertEqual(sum(position.block == "F" for position in schedule), 720)
            self.assertEqual(sum(position.block == "R" for position in schedule), 7200)
            per_class_fixed = [sum(p.block == "F" and p.class_index == c for p in schedule) for c in range(18)]
            per_class_replace = [sum(p.block == "R" and p.class_index == c for p in schedule) for c in range(18)]
            self.assertEqual(per_class_fixed, [40] * 18)
            self.assertEqual(per_class_replace, [400] * 18)
            self.assertEqual(sum((p.weight for p in schedule)), 1)
            for class_index in range(18):
                class_positions = [p for p in schedule if p.class_index == class_index]
                self.assertEqual(sum(p.weight for p in class_positions if p.block == "F"), Fraction(1, 27))
                self.assertEqual(sum(p.weight for p in class_positions if p.block == "R"), Fraction(1, 54))
            replacement_counts = {}
            for position in schedule:
                if position.block == "R":
                    replacement_counts[(position.class_index, position.row_index)] = replacement_counts.get(
                        (position.class_index, position.row_index), 0
                    ) + 1
            expected_repeat = 400 // pool_size
            self.assertEqual(set(replacement_counts.values()), {expected_repeat})
            self.assertEqual(len(replacement_counts), pool_size * 18)

    def test_d0_uses_same_official_rows_in_both_blocks(self):
        official, replacement = _row_pools(40, reuse_official=True)
        schedule = build_epoch_schedule(20261207, 1, 1, official, replacement)
        counts = {}
        for position in schedule:
            counts[(position.block, position.class_index, position.row_index)] = counts.get(
                (position.block, position.class_index, position.row_index), 0
            ) + 1
        for class_index in range(18):
            for row in official[class_index]:
                self.assertEqual(counts[("F", class_index, row)], 1)
                self.assertEqual(counts[("R", class_index, row)], 10)

    def test_d0_rejects_a_different_40_row_replacement_pool(self):
        official, _ = _row_pools(40, reuse_official=True)
        replacement = {
            class_index: tuple(("different", class_index, row) for row in range(40))
            for class_index in range(18)
        }
        with self.assertRaisesRegex(ScheduleError, "same 40 official rows"):
            build_epoch_schedule(20261207, 0, 1, official, replacement)

    def test_position_hash_order_is_repeatable(self):
        official, replacement = _row_pools(50)
        first = build_epoch_schedule(20261207, 2, 1, official, replacement)
        second = build_epoch_schedule(20261207, 2, 1, official, replacement)
        self.assertEqual([p.position_hash for p in first], [p.position_hash for p in second])
        self.assertEqual([p.row_index for p in first], [p.row_index for p in second])

    def test_uneven_microbatch_fp32_gradient_accumulation_parity(self):
        result = verify_weighted_gradient_accumulation()
        self.assertEqual(result["device"], "cpu")
        self.assertEqual(result["dtype"], "float32")
        self.assertEqual(result["positions_per_microbatch"], 4)
        self.assertEqual(result["microbatches"], 9)
        self.assertTrue(result["attention_mask_applied"])
        self.assertGreater(result["padded_token_slots"], 0)
        self.assertNotEqual(len(set(result["fixed_positions_per_microbatch"])), 1)
        self.assertLessEqual(result["max_abs_diff"], 1e-6)
        self.assertLessEqual(result["max_rel_diff"], 1e-5)


class TestWholeComponentTiers(unittest.TestCase):
    def test_exact_nested_tiers_never_split_components(self):
        components = [_component(index, size=2) for index in range(10)]
        plan = select_nested_tiers(
            components, (2, 4, 6, 8, 10), expected_n=20, funded_sizes=(2, 4, 6, 8, 10)
        )
        self.assertEqual(plan["primary_tier"], "D10")
        for smaller, larger in ((2, 4), (4, 6), (6, 8), (8, 10)):
            self.assertTrue(
                set(plan["selected_tiers"][f"D{smaller}"]).issubset(
                    plan["selected_tiers"][f"D{larger}"]
                )
            )
        member_to_component = {
            member: set(component.member_hashes)
            for component in components
            for member in component.member_hashes
        }
        for tier, members in plan["selected_tiers"].items():
            selected = set(members)
            self.assertEqual(len(selected), int(tier[1:]))
            for component in components:
                overlap = selected.intersection(component.member_hashes)
                self.assertIn(len(overlap), (0, component.size))
        self.assertTrue(member_to_component)

    def test_infeasible_intermediate_tier_is_recorded_as_skipped(self):
        components = [_component(100, 2, "a"), _component(101, 2, "b"), _component(102, 3, "c")]
        plan = select_nested_tiers(components, (2, 3, 4), expected_n=7, funded_sizes=(2, 3, 4))
        self.assertEqual(plan["primary_tier"], "D4")
        self.assertIn("D3", plan["skipped_tiers"])
        self.assertEqual(plan["skipped_tiers"]["D3"], "NO_NESTED_WHOLE_COMPONENT_SUBSET")
        self.assertIn("D2", plan["selected_tiers"])

    def test_hash_order_is_stable_when_input_components_are_reversed(self):
        components = [_component(index) for index in range(6)]
        first = select_nested_tiers(
            components, (2, 4, 6, 8, 10), expected_n=12, funded_sizes=(2, 4, 6, 8, 10)
        )
        second = select_nested_tiers(
            list(reversed(components)),
            (2, 4, 6, 8, 10),
            expected_n=12,
            funded_sizes=(2, 4, 6, 8, 10),
        )
        self.assertEqual(first["selected_tiers"], second["selected_tiers"])

    def test_stratum_imbalance_precedes_earlier_component_tie_break(self):
        same_stratum = [_component(index, size=1) for index in range(10)]
        plan = select_nested_tiers(same_stratum, (2,), expected_n=10, funded_sizes=(2,))
        earliest = sorted(same_stratum, key=component_order_key)[:2]
        expected_members = {
            member for component in earliest for member in component.member_hashes
        }
        self.assertEqual(set(plan["selected_tiers"]["D2"]), expected_members)

        balanced_components = [
            PromptComponent(
                (hashlib.sha256(f"balance-{index}".encode("utf-8")).hexdigest(),),
                {"A" if index < 5 else "B": 1},
            )
            for index in range(10)
        ]
        balanced = select_nested_tiers(
            balanced_components, (2,), expected_n=10, funded_sizes=(2,)
        )
        self.assertEqual(balanced["stratum_counts"]["D2"], {"A": 1, "B": 1})
        self.assertEqual(balanced["imbalance_by_tier"]["D2"], 0)

    def test_selection_fails_closed_without_verified_fit_budget(self):
        components = [_component(index, size=2) for index in range(10)]
        unbudgeted = select_nested_tiers(components, (2, 4), expected_n=20)
        self.assertIsNone(unbudgeted["primary_tier"])
        self.assertFalse(unbudgeted["resource_cap_verified"])
        self.assertEqual(unbudgeted["skipped_tiers"]["D2"], "RESOURCE_CAP_NOT_VERIFIED")
        budgeted = select_nested_tiers(
            components, (2, 4), expected_n=20, funded_sizes=(2,)
        )
        self.assertEqual(budgeted["primary_tier"], "D2")
        self.assertEqual(budgeted["skipped_tiers"]["D4"], "RESOURCE_CAP_NOT_VERIFIED")


class TestS1EvaluationAndBootstrap(unittest.TestCase):
    def test_bootstrap_digest_and_raw_unicode_string_order(self):
        draws, digest = bootstrap_draw_matrix()
        self.assertEqual(draws.shape, (BOOTSTRAP_DRAWS, 50))
        self.assertEqual(draws.dtype, np.int64)
        self.assertEqual(digest, BOOTSTRAP_SHA256)
        raw_ids = [f"prompt-{index}" for index in range(50)]
        ranks = rank_prompt_ids(raw_ids)
        self.assertEqual(len(set(ranks.values())), 50)
        self.assertLess(ranks["prompt-10"], ranks["prompt-2"])

    def test_two_seed_logits_are_averaged_in_fp64_and_ties_choose_lowest(self):
        logits = np.zeros((2, 900, 18), dtype=np.float32)
        average, probabilities, winners = average_two_seed_logits(logits)
        self.assertEqual(average.dtype, np.float64)
        self.assertEqual(probabilities.dtype, np.float64)
        self.assertEqual(set(winners.tolist()), {0})
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-14, rtol=1e-14)

    def test_synthetic_metrics_cover_bootstrap_and_all_eight_gate_checks(self):
        result = synthetic_metric_preflight()
        self.assertEqual(result["bootstrap"]["draws_sha256_le_i8_C"], BOOTSTRAP_SHA256)
        self.assertEqual(
            {item["draws_sha256_le_i8_C"] for item in result["per_seed_bootstrap"].values()},
            {BOOTSTRAP_SHA256},
        )
        self.assertEqual(result["continuation_gate"]["criterion_count"], 8)
        self.assertEqual(result["continuation_gate"]["passed_count"], 8)
        self.assertTrue(result["continuation_gate"]["all_pass"])
        self.assertEqual(result["switches"]["rescues"] - result["switches"]["losses"], result["net_hits"])
        self.assertEqual(len(result["per_fold_net_hits"]), 5)
        self.assertEqual(len(result["per_seed_net_hits"]), 2)
        self.assertEqual(result["length_fold_count"], 5)
        self.assertEqual(result["pooled_length_bin_count"], 4)
        self.assertFalse(result["prompt_identifier_strings_written"])
        self.assertFalse(result["history_distance"]["historical_predictions_read"])

    def test_continuation_gate_blocks_any_failed_required_check(self):
        good = continuation_gate(
            net_hits=9,
            seed_net_hits=(1, 1),
            fold_net_hits=(1, 1, 1, 1, -1),
            delta_ll=0.02,
            delta_ba_ci_low=0.0001,
            contamination_count=0,
            recalculation_blockers=0,
        )
        self.assertEqual(good["criterion_count"], 8)
        self.assertTrue(good["all_pass"])
        blocked = continuation_gate(
            net_hits=8,
            seed_net_hits=(1, 0),
            fold_net_hits=(1, 1, 1, -1, -1),
            delta_ll=0.03,
            delta_ba_ci_low=0,
            contamination_count=1,
            recalculation_blockers=1,
            all_required_unrounded=False,
        )
        self.assertFalse(blocked["all_pass"])
        self.assertEqual(blocked["passed_count"], 0)


class TestFailClosedCliAndReceipts(unittest.TestCase):
    def test_train_and_score_cli_fail_closed(self):
        for mode in ("train", "score"):
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = s1_cli.main(["--mode", mode])
            self.assertNotEqual(exit_code, 0)
            message = json.loads(stdout.getvalue())
            self.assertEqual(message["status"], "BLOCKED")
            self.assertEqual(message["blocker"], "READY_PENDING_AUTH")
            self.assertEqual(message["data_status"], "WAITING_A400")
            self.assertEqual(message["current_admitted_complete_prompts_N"], 0)
            self.assertFalse(message["real_training_executed"])
            self.assertFalse(message["real_scoring_executed"])

    def test_run_matrix_has_fifty_redacted_fit_rows(self):
        with RUN_MATRIX.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 50)
        self.assertEqual({row["arm"] for row in rows}, {"D0", "D50", "D100", "D200", "D400"})
        self.assertEqual(sum(row["arm"] == "D0" for row in rows), 10)
        self.assertTrue(all(row["execution_status"] == "NOT_STARTED" for row in rows))
        self.assertTrue(all(row["resource_authorization"] == "PENDING_CONTROLLER" for row in rows))
        self.assertTrue(all("/Users/" not in " ".join(row.values()) for row in rows))

    def test_preflight_receipt_is_immutable_during_unittest(self):
        self.assertTrue(PREFLIGHT_RECEIPT.is_file())
        before = hashlib.sha256(PREFLIGHT_RECEIPT.read_bytes()).hexdigest()
        receipt = json.loads(PREFLIGHT_RECEIPT.read_text(encoding="utf-8"))
        self.assertEqual(receipt["status"], "PASS")
        self.assertEqual(receipt["scope"], "synthetic_only")
        self.assertEqual(receipt["bootstrap_draw_matrix_calls"], 1)
        self.assertTrue(receipt["bootstrap_draw_matrix_shared"])
        after = hashlib.sha256(PREFLIGHT_RECEIPT.read_bytes()).hexdigest()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
