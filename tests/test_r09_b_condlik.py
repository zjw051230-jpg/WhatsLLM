from __future__ import annotations

import ast
import hashlib
import json
import math
import pathlib
import re
import types
import unittest

import numpy as np
import torch

from whatsllm.experiments.r09 import contracts
from whatsllm.experiments.r09.track_b_condlik import (
    ConditionedTokenIds,
    PrefixKVCache,
    ReferenceBank,
    ReferenceEntry,
    build_b02_derangement_scores,
    build_conditioned_token_ids,
    build_content_skeleton,
    pad_conditioned_token_ids,
    run_track_b_cv,
    run_track_b_pilot_gate,
    score_b03_cosine_control,
    score_conditionals_batch,
    score_conditional_likelihood_kv,
    score_target_logprob_from_logits,
    select_fold_reference_bank,
    softmax_class_probabilities,
    validate_reference_bank,
    _score_target_bank,
    _clone_tree,
    _monitor_boundary,
)


class BoundaryTokenizer:
    """Fixture with a merge that exists only after raw field concatenation."""

    bos_token_id = 1
    eos_token_id = 1
    pad_token_id = 0
    all_special_ids = [0, 1]

    def __init__(self) -> None:
        self.table = {
            "Content:\n": [2, 3],
            "\nPassage:\n": [4, 5],
            "\n\nContent:\n": [6, 7],
            "\n\n": [8],
            "x": [20, 21, 22],
            "none": [23],
            " none": [24],
            "r": [25],
            "ref": [26, 27],
        }

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "\nPassage:\nx":
            return [999]
        if text in self.table:
            return list(self.table[text])
        if not text:
            return []
        return [100 + (ord(char) % 800) for char in text]


class FakeDynamicCache:
    def __init__(self, hidden):
        self.hidden = hidden

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.hidden

    def to_legacy_cache(self):
        return (self.hidden,)

    @classmethod
    def from_legacy_cache(cls, values):
        return cls(values[0])


class TinyCausalLM(torch.nn.Module):
    """Small deterministic causal LM whose cache stores the accumulated state."""

    def __init__(self, vocab_size: int = 1200, width: int = 12) -> None:
        super().__init__()
        torch.manual_seed(17)
        self.embedding = torch.nn.Embedding(vocab_size, width)
        self.projection = torch.nn.Linear(width, vocab_size, bias=False)
        self.forward_calls = []
        self.dynamic_cache = False

    def forward(self, input_ids, attention_mask=None, use_cache=False, past_key_values=None):
        self.forward_calls.append(
            {
                "input_ids": input_ids.detach().cpu().tolist(),
                "use_cache": bool(use_cache),
                "past_present": past_key_values is not None,
            }
        )
        embedded = self.embedding(input_ids)
        if past_key_values is None:
            previous = torch.zeros((input_ids.shape[0], 1, embedded.shape[-1]), device=embedded.device)
        else:
            previous = past_key_values[0]
        hidden = torch.cumsum(embedded, dim=1) + previous
        logits = self.projection(hidden)
        present = None
        if use_cache:
            last = hidden[:, -1:, :].clone()
            present = FakeDynamicCache(last) if self.dynamic_cache else (last,)
        return types.SimpleNamespace(logits=logits, past_key_values=present)


class SafeMonitor:
    def __init__(self) -> None:
        self.boundaries = 0

    def fit_boundary(self):
        self.boundaries += 1
        return {"safe": True}


class InFlightMonitor:
    def __init__(self):
        self.calls = []

    def fit_boundary(self):
        self.calls.append((True, False))

    def check(self, force=False, in_flight=False):
        self.calls.append((force, in_flight))


class LegacyCheckMonitor:
    def __init__(self):
        self.calls = []

    def check(self, force=False):
        self.calls.append(force)

    def check_if_due(self):
        self.boundaries += 1
        return {"safe": True}


class FakeClock:
    def __init__(self) -> None:
        self.value = 0.0

    def __call__(self) -> float:
        return self.value


def make_rows(source: str, prompt_index: int, fold: int | None, prefix: str):
    fingerprint = hashlib.sha256(f"{source}-prompt-{prompt_index}".encode()).hexdigest()
    rows = []
    for class_index, label in enumerate(contracts.LABELS):
        marker = f"CLASS{class_index:02d}"
        if source == "official":
            text = "TARGET" + marker + " " + " ".join(f"T{prompt_index}C{class_index}W{word}" for word in range(20))
        else:
            text = "REFERENCE" + marker + " " + " ".join(f"R{prompt_index}C{class_index}W{word}" for word in range(20))
        row = {
            "canonical_fit_id": f"{prefix}-p{prompt_index}-row-{class_index:02d}",
            "canonical_prompt_id": f"{prefix}-prompt-{prompt_index}",
            "prompt_id": f"{prefix}-prompt-{prompt_index}",
            "prompt_key": f"{source}::{prefix}-prompt-{prompt_index}",
            "label": label,
            "source_group": source,
            "text": text,
            "exact_prompt_sha256": fingerprint,
        }
        if fold is not None:
            row["fold"] = fold
        rows.append(row)
    return rows


def make_synthetic_data():
    p1_rows = []
    for prompt_index in range(4):
        p1_rows.extend(make_rows("p1", prompt_index, None, "p1"))
    official_rows = []
    for fold in range(5):
        official_rows.extend(make_rows("official", fold, fold, "official"))
    return official_rows, p1_rows


class LabelScorer:
    def __init__(self, time_step: float = 0.0) -> None:
        self.time_step = time_step
        self.calls = 0

    def __call__(self, target_text, reference_text=None, **options):
        self.calls += 1
        if self.time_step:
            test_clock.value += self.time_step
        if reference_text is None:
            return 0.0
        target_match = re.search(r"CLASS(\d{2})", target_text)
        reference_match = re.search(r"CLASS(\d{2})", reference_text)
        if target_match and reference_match and target_match.group(1) == reference_match.group(1):
            return 0.25 if not options.get("direct_reference") else 0.08
        return 0.0


test_clock = FakeClock()


class TrackBContentAndTokensTests(unittest.TestCase):
    def test_golden_unicode_skeleton(self):
        self.assertEqual(
            build_content_skeleton("THE café, and Café! We're — Ωmega; 3.14, in the wild."),
            "14 3 café wild ωmega",
        )
        self.assertEqual(build_content_skeleton("the and we're in"), "none")
        self.assertEqual(build_content_skeleton("🙂 !!! ..."), "none")
        self.assertEqual(build_content_skeleton("Ｆｕｌｌｗｉｄｔｈ ＴＨＥ token"), "fullwidth token")
        self.assertTrue(build_content_skeleton(""))

    def test_separate_target_ids_masks_shifts_and_denominator(self):
        tokenizer = BoundaryTokenizer()
        conditioned = build_conditioned_token_ids(tokenizer, "x", "ref")
        self.assertEqual(conditioned.target_ids, tuple(tokenizer.encode("x", add_special_tokens=False)))
        self.assertNotEqual(tokenizer.encode("\nPassage:\nx", add_special_tokens=False), list(conditioned.target_ids))
        self.assertTrue(all(label == -100 for label in conditioned.labels[: len(conditioned.prefix_ids)]))
        self.assertEqual(conditioned.labels[-len(conditioned.target_ids) :], conditioned.target_ids)
        self.assertEqual(conditioned.prefix_ids[-len(tokenizer.encode("\nPassage:\n")) :], tuple(tokenizer.encode("\nPassage:\n")))

        logits = np.zeros((len(conditioned.input_ids), 1200), dtype=np.float32)
        for offset, token_id in enumerate(conditioned.target_ids):
            logits[len(conditioned.prefix_ids) - 1 + offset, token_id] = 4.0 + offset
        details = score_target_logprob_from_logits(logits, conditioned, return_details=True)
        self.assertEqual(details.n_scored_tokens, len(conditioned.target_ids))
        self.assertEqual(len(details.target_logprobs), len(conditioned.target_ids))
        expected = []
        for offset, token_id in enumerate(conditioned.target_ids):
            row = logits[len(conditioned.prefix_ids) - 1 + offset]
            expected.append(float(row[token_id] - (np.max(row) + np.log(np.exp(row - np.max(row)).sum()))))
        self.assertAlmostEqual(details.mean_logprob, sum(expected) / len(expected), places=6)

        no_reference = build_conditioned_token_ids(tokenizer, "x", None)
        self.assertEqual(no_reference.target_ids, conditioned.target_ids)
        empty = build_conditioned_token_ids(tokenizer, "", "ref")
        empty_logits = np.zeros((len(empty.input_ids), 1200), dtype=np.float32)
        self.assertEqual(score_target_logprob_from_logits(empty_logits, empty), 0.0)
        empty_details = score_target_logprob_from_logits(empty_logits, empty, return_details=True)
        self.assertEqual(empty_details.n_scored_tokens, 0)

        padded = pad_conditioned_token_ids([conditioned, empty], tokenizer.pad_token_id)
        self.assertTrue(np.all(padded["labels"][:, : min(len(conditioned.input_ids), len(empty.input_ids))][0, : len(conditioned.prefix_ids)] == -100))
        short_length = len(empty.input_ids)
        self.assertTrue(np.all(padded["attention_mask"][1, short_length:] == False))
        self.assertTrue(np.all(padded["target_mask"][1, short_length:] == False))
        self.assertTrue(np.all(padded["labels"][1, short_length:] == -100))

    def test_direct_control_uses_same_standalone_target(self):
        tokenizer = BoundaryTokenizer()
        direct = build_conditioned_token_ids(tokenizer, "x", "ref", direct_reference=True)
        direct_baseline = build_conditioned_token_ids(tokenizer, "x", None, direct_reference=True)
        self.assertEqual(direct.target_ids, direct_baseline.target_ids)
        self.assertEqual(direct.target_ids, tuple(tokenizer.encode("x", add_special_tokens=False)))
        self.assertNotIn(23, direct.prefix_ids)


class TrackBScoringTests(unittest.TestCase):
    def test_kv_cache_reuse_matches_full_uncached_scores(self):
        tokenizer = BoundaryTokenizer()
        model = TinyCausalLM()
        cache = PrefixKVCache()
        first = score_conditional_likelihood_kv(model, tokenizer, "ref", "x", kv_cache=cache, snapshot_id="tiny")
        model.forward_calls.clear()
        second = score_conditional_likelihood_kv(model, tokenizer, "ref", "ref", kv_cache=cache, snapshot_id="tiny")
        first_full = score_conditional_likelihood_kv(model, tokenizer, "ref", "x", kv_cache=None, snapshot_id="tiny")
        second_full = score_conditional_likelihood_kv(model, tokenizer, "ref", "ref", kv_cache=None, snapshot_id="tiny")
        self.assertLessEqual(abs(first - first_full), 1e-5)
        self.assertLessEqual(abs(second - second_full), 1e-5)
        self.assertEqual(cache.prefix_computations, 1)
        self.assertGreaterEqual(cache.reuse_count, 1)
        self.assertGreater(cache.reused_prefix_tokens, 0)
        target_ids = tokenizer.encode("ref", add_special_tokens=False)
        target_only_calls = [
            call
            for call in model.forward_calls[:2]
            if call["input_ids"] == [target_ids[:-1]] and call["use_cache"] is False
        ]
        self.assertEqual(len(target_only_calls), 1)

    def test_prefix_cache_lru_is_bounded_and_dynamic_cache_is_cloned(self):
        tokenizer = BoundaryTokenizer()
        model = TinyCausalLM()
        model.dynamic_cache = True
        self.assertEqual(PrefixKVCache().max_entries, 36)
        cache = PrefixKVCache(max_entries=1)
        one = score_conditional_likelihood_kv(model, tokenizer, "r", "x", kv_cache=cache, snapshot_id="tiny")
        legacy = FakeDynamicCache(torch.ones((1, 1, 4)))
        cloned = _clone_tree(legacy)
        self.assertIsNot(cloned, legacy)
        self.assertNotEqual(cloned.hidden.data_ptr(), legacy.hidden.data_ptr())
        two = score_conditional_likelihood_kv(model, tokenizer, "ref", "x", kv_cache=cache, snapshot_id="tiny")
        one_full = score_conditional_likelihood_kv(model, tokenizer, "r", "x", snapshot_id="tiny")
        two_full = score_conditional_likelihood_kv(model, tokenizer, "ref", "x", snapshot_id="tiny")
        self.assertLessEqual(abs(one - one_full), 1e-5)
        self.assertLessEqual(abs(two - two_full), 1e-5)
        self.assertEqual(cache.max_entries, 1)
        self.assertEqual(cache.entry_count, 1)

    def test_singleton_and_right_padded_batch_parity(self):
        tokenizer = BoundaryTokenizer()
        model = TinyCausalLM()
        targets = ["x", "ref"]
        references = ["r", "ref"]
        batch = score_conditionals_batch(model, tokenizer, targets, references)
        singleton = np.asarray(
            [score_conditional_likelihood_kv(model, tokenizer, ref, target) for target, ref in zip(targets, references)],
            dtype=np.float32,
        )
        np.testing.assert_allclose(batch, singleton, atol=1e-6, rtol=0)

    def test_b02_exact_derangement_and_b03_reference_identity(self):
        scores = np.arange(18, dtype=np.float64)
        result = build_b02_derangement_scores(scores, seed=55, return_permutations=True)
        self.assertEqual(sorted(result.scores.tolist()), scores.tolist())
        self.assertTrue(np.all(result.permutations != np.arange(18)))
        vectors = np.eye(18, dtype=np.float64)
        output = score_b03_cosine_control(vectors[0], vectors, reference_ids=[f"r{i}" for i in range(18)], b01_reference_ids=[f"r{i}" for i in range(18)])
        self.assertAlmostEqual(output[0], 16.0)
        self.assertAlmostEqual(output[1], 0.0)
        with self.assertRaises(ValueError):
            score_b03_cosine_control(vectors[0], vectors, reference_ids=[f"r{i}" for i in range(18)], b01_reference_ids=[f"x{i}" for i in range(18)])
        np.testing.assert_allclose(softmax_class_probabilities(np.zeros(18)), np.full(18, 1 / 18))

    def test_contention_monitor_accepts_in_flight_and_legacy_signatures(self):
        monitor = InFlightMonitor()
        _monitor_boundary(monitor, initial=True)
        _monitor_boundary(monitor, in_flight=True)
        self.assertIn((False, True), monitor.calls)
        legacy = LegacyCheckMonitor()
        _monitor_boundary(legacy, in_flight=True)
        self.assertEqual(legacy.calls, [False])


class TrackBReferenceAndGateTests(unittest.TestCase):
    def test_reference_bank_excludes_outer_inner_and_same_prompt_rows(self):
        official, p1 = make_synthetic_data()
        target = next(row for row in official if row["fold"] == 0)
        scored = [row for row in official if row["fold"] == 0]
        bank = select_fold_reference_bank(official + p1, target, scored_rows=scored, outer_fold=0)
        self.assertTrue(bank.eligible)
        self.assertEqual(len(bank.entries), 18)
        self.assertEqual(bank.source_group, "p1")
        self.assertEqual({entry.body_slot_length for entry in bank.entries}, {bank.body_slot_length})
        self.assertEqual({entry.anchor_slot_length for entry in bank.entries}, {bank.anchor_slot_length})
        self.assertTrue(all(entry.fold != 0 for entry in bank.entries))
        self.assertTrue(all(entry.prompt_key not in {row["prompt_key"] for row in scored} for entry in bank.entries))
        audit_text = repr(bank.audit_manifest())
        self.assertNotIn("REFERENCECLASS", audit_text)
        validate_reference_bank(bank, scored, outer_fold=0)

        leaked_entry = bank.entries[0]
        contaminated = ReferenceEntry(**{**leaked_entry.__dict__, "prompt_key": target["prompt_key"]})
        bad_bank = ReferenceBank((contaminated, *bank.entries[1:]), bank.target_id, bank.target_prompt_key, bank.source_group, bank.body_slot_length, bank.anchor_slot_length, True)
        with self.assertRaises(ValueError):
            validate_reference_bank(bad_bank, scored, outer_fold=0)

        inner_target = next(row for row in official if row["fold"] == 1)
        inner_bank = select_fold_reference_bank(official, inner_target, scored_rows=[row for row in official if row["fold"] == 1], outer_fold=0, inner_fold=1)
        self.assertEqual(inner_bank.source_group, "official")
        self.assertTrue(all(entry.fold not in {0, 1} for entry in inner_bank.entries))

    def test_p1_normalized_prompt_hash_collision_rejects_candidate_prompt(self):
        official, p1 = make_synthetic_data()
        target = official[0].copy()
        collision = hashlib.sha256(b"shared-normalized-prompt").hexdigest()
        target["exact_prompt_sha256"] = ""
        target["prompt_hash"] = "legacy-target-fingerprint"
        target["prompt_sent_normalized_hash"] = collision
        for row in p1:
            row["exact_prompt_sha256"] = ""
            row["prompt_hash"] = f"legacy-{row['prompt_id']}"
            if row["prompt_id"] == "p1-prompt-0":
                row["prompt_sent_normalized_hash"] = collision
            else:
                row["prompt_sent_normalized_hash"] = hashlib.sha256(row["prompt_id"].encode()).hexdigest()
        bank = select_fold_reference_bank(p1, target, scored_rows=[target])
        self.assertTrue(bank.eligible)
        self.assertNotIn("p1::p1-prompt-0", {entry.prompt_key for entry in bank.entries})
        self.assertTrue(all(entry.prompt_fingerprint != collision for entry in bank.entries))

    def test_coverage_fallback_returns_uniform_probabilities(self):
        official, p1 = make_synthetic_data()
        target = official[0]
        bank = select_fold_reference_bank([], target, scored_rows=[target], outer_fold=0)
        self.assertFalse(bank.eligible)
        arms = _score_target_bank(target, bank, LabelScorer(), embedding_fn=None, seed=5)
        for probabilities in arms[:3]:
            np.testing.assert_allclose(probabilities, np.full(18, 1 / 18))

    def test_36_target_pilot_and_five_fold_synthetic_smoke(self):
        official, p1 = make_synthetic_data()
        scorer = LabelScorer()
        pilot = run_track_b_pilot_gate(
            p1,
            scorer,
            contention_monitor=SafeMonitor(),
            expected_outer_targets=len(official),
            inner_slice_targets=4 * len(official),
        )
        self.assertEqual(pilot["targets"], 36)
        self.assertEqual(pilot["status"], "PILOT_PASSED")
        self.assertEqual(pilot["metrics"]["eligible_targets"], 36)
        self.assertGreaterEqual(pilot["metrics"]["mean_same_class_uplift_nats_per_token"], 0.01)
        self.assertGreaterEqual(pilot["metrics"]["pairwise_wins"], pilot["metrics"]["b02_pairwise_wins"] + 0.03)
        json.dumps(pilot)

        scorer = LabelScorer()
        result = run_track_b_cv(official, p1, scorer, contention_monitor=SafeMonitor())
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["folds_completed"], [0, 1, 2, 3, 4])
        self.assertEqual(result["targets_scored"], len(official))
        self.assertFalse(result["manifest"]["reference_text_emitted"])
        self.assertIn("mean_reference_bank_selection_seconds", pilot["metrics"])
        self.assertGreaterEqual(pilot["metrics"]["projected_outer_stage_seconds_with_1_5_reserve"], pilot["metrics"]["projected_reference_selection_seconds_with_1_5_reserve"])
        json.dumps(result)

    def test_time_cap_refuses_pilot(self):
        global test_clock
        official, p1 = make_synthetic_data()
        test_clock = FakeClock()
        scorer = LabelScorer(time_step=0.3)
        result = run_track_b_pilot_gate(
            p1,
            scorer,
            contention_monitor=SafeMonitor(),
            time_cap_seconds=0.5,
            expected_outer_targets=len(official),
            inner_slice_targets=0,
            clock_fn=test_clock,
        )
        self.assertEqual(result["status"], "CAP_REFUSED")
        json.dumps(result)
        test_clock = FakeClock()


class TrackBStaticSafetyTests(unittest.TestCase):
    def test_static_ast_has_no_executable_serialization_or_removal_calls(self):
        module_path = pathlib.Path(__file__).parents[1] / "src/whatsllm/experiments/r09/track_b_condlik.py"
        forbidden = ("pick" + "le", "job" + "lib", "un" + "link", "re" + "move", "r" + "mtree")
        forbidden_attrs = {"un" + "link", "r" + "mtree"}
        for source_path in (module_path, pathlib.Path(__file__)):
            source = source_path.read_text(encoding="utf-8")
            tree = ast.parse(source)
            self.assertFalse(any(term in source.casefold() for term in forbidden))
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, forbidden_attrs)
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, {"re" + "move", "r" + "mtree", "un" + "link"})


if __name__ == "__main__":
    unittest.main()
