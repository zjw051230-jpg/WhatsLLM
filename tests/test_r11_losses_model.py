from __future__ import annotations

import types
import unittest

import numpy as np
import pandas as pd
import torch
from torch import nn

from whatsllm.experiments.r11.contracts import (
    EDGE_WEIGHTS,
    GROUP_INDICES,
    LABEL_TO_INDEX,
    N_LABELS,
    PAIR_EDGES,
    R11ContractError,
)
from whatsllm.experiments.r11.losses_and_batches import (
    build_epoch_plan,
    class_incident_edge_mass,
    edge_weight_sum,
    group_microbatch_positions,
    make_swap_tasks,
    step_group_losses,
    step_objective,
    step_microbatch_objective,
    supervised_contrastive_loss,
    swap_delta,
    swap_loss,
    weighted_swap_loss,
)
from whatsllm.experiments.r11.model import (
    DebertaAttributionModel,
    LORA_PARAMETER_COUNT,
    LoRALinear,
    find_r11_lora_targets,
    head_parameter_count,
    inject_r11_lora,
    lora_parameter_count,
    pool_final_hidden,
    tokenize_texts,
)
from whatsllm.schema import CANONICAL_LABELS


def _fit_frame(excluded=(0,)):
    rows = []
    for fold in range(5):
        if fold in excluded:
            continue
        for prompt_ix in range(10):
            prompt = f"D{fold}-{prompt_ix:02d}"
            for label in CANONICAL_LABELS:
                rows.append({"id": f"d-{len(rows)}", "prompt_id": prompt, "label": label,
                             "fold": fold, "source_group": "official"})
    for prompt_ix in range(137):
        for label in CANONICAL_LABELS:
            rows.append({"id": f"p1-{prompt_ix}-{label}", "prompt_id": f"P1-{prompt_ix:03d}",
                         "label": label, "fold": -1, "source_group": "p1"})
    for prompt_ix in range(69):
        count = 11 if prompt_ix < 61 else 12
        for label_ix in range(count):
            rows.append({"id": f"p2-{prompt_ix}-{label_ix}", "prompt_id": f"P2-{prompt_ix:03d}",
                         "label": CANONICAL_LABELS[label_ix], "fold": -1, "source_group": "p2"})
    return pd.DataFrame(rows)


class SwapLossTests(unittest.TestCase):
    def test_exact_fp64_values_and_swap_direction(self):
        zero_a = torch.zeros(18, dtype=torch.float64)
        zero_b = torch.zeros(18, dtype=torch.float64)
        self.assertAlmostEqual(float(swap_loss(zero_a, zero_b, 0, 1)), np.log(2.0), places=14)
        a = zero_a.clone(); b = zero_b.clone()
        a[0], a[1] = 2.0, 0.0
        b[0], b[1] = 0.0, 2.0
        self.assertAlmostEqual(float(swap_delta(a, b, 0, 1)), 4.0, places=14)
        self.assertAlmostEqual(float(swap_loss(a, b, 0, 1)), 0.018149927917809738, places=13)
        self.assertAlmostEqual(float(swap_loss(b, a, 0, 1)), 4.0181499279178094, places=13)
        self.assertAlmostEqual(float(swap_loss(b, a, 1, 0)), float(swap_loss(a, b, 0, 1)), places=14)
        matrix = torch.zeros((2, 18), dtype=torch.float64)
        matrix[0, 0], matrix[1, 0], matrix[1, 1] = 2.0, 0.0, 2.0
        weighted = weighted_swap_loss(matrix, [0], [1], [0], [1.0])
        self.assertEqual(weighted.dtype, torch.float64)
        self.assertAlmostEqual(float(weighted), 0.018149927917809738, places=13)

    def test_shift_invariances_and_edge_mass(self):
        generator = torch.Generator().manual_seed(11)
        a = torch.randn(18, dtype=torch.float64, generator=generator)
        b = torch.randn(18, dtype=torch.float64, generator=generator)
        baseline = swap_loss(a, b, 0, 1)
        shared = torch.randn(18, dtype=torch.float64, generator=generator)
        self.assertAlmostEqual(float(swap_loss(a + shared, b + shared, 0, 1)), float(baseline), places=14)
        self.assertAlmostEqual(float(swap_loss(a + 7.0, b - 3.0, 0, 1)), float(baseline), places=14)
        self.assertAlmostEqual(edge_weight_sum(), 1.0, places=14)
        for index in range(18):
            self.assertAlmostEqual(class_incident_edge_mass(index), 1 / 9, places=14)
        self.assertEqual(len(set(PAIR_EDGES)), 48)
        self.assertEqual(len(EDGE_WEIGHTS), 48)

    def test_epoch_steps_masses_and_prompt_singleton_rotation(self):
        outer = _fit_frame((0,))
        double = _fit_frame((0, 1))
        plan_outer = build_epoch_plan(outer, seed=20261207, excluded_folds=(0,), epoch=0)
        plan_outer_next = build_epoch_plan(outer, seed=20261207, excluded_folds=(0,), epoch=1)
        plan_double = build_epoch_plan(double, seed=20261207, excluded_folds=(0, 1), epoch=0)
        self.assertEqual(plan_outer.n_steps, 111)
        self.assertEqual(plan_double.n_steps, 106)
        self.assertEqual(sum(step.kind == "official_pair" for step in plan_outer.steps), 20)
        self.assertEqual(sum(step.kind == "p1_pair" for step in plan_outer.steps), 68)
        self.assertEqual(sum(step.kind == "p1_singleton" for step in plan_outer.steps), 1)
        self.assertEqual(sum(step.kind == "p2_ce" for step in plan_outer.steps), 22)
        singleton0 = next(step.prompt_ids[0] for step in plan_outer.steps if step.kind == "p1_singleton")
        singleton1 = next(step.prompt_ids[0] for step in plan_outer_next.steps if step.kind == "p1_singleton")
        self.assertNotEqual(singleton0, singleton1)
        for plan in (plan_outer, plan_double):
            occurrences = np.zeros(len(plan.row_weights), dtype=np.int64)
            for step in plan.steps:
                occurrences[np.asarray(step.row_indices)] += 1
            np.testing.assert_array_equal(occurrences, np.ones_like(occurrences))
            self.assertAlmostEqual(sum(sum(step.aux_prompt_weights) for step in plan.steps), 1.0, places=14)

    def test_matched_and_cross_prompt_tasks_share_edges_without_self_pairs(self):
        frame = _fit_frame()
        plan = build_epoch_plan(frame, seed=20261207, excluded_folds=(0,), epoch=0)
        step = next(item for item in plan.steps if item.kind == "official_pair")
        matched = make_swap_tasks(frame, step, "M")
        cross = make_swap_tasks(frame, step, "X")
        self.assertEqual(len(matched.edge_indices), 96)
        self.assertEqual(len(cross.edge_indices), 96)
        np.testing.assert_array_equal(matched.edge_indices, cross.edge_indices)
        np.testing.assert_array_equal(matched.weights, cross.weights)
        self.assertTrue(np.all(cross.left_rows != cross.right_rows))
        prompt_by_local = {ix: str(frame.iloc[row].prompt_id) for ix, row in enumerate(step.row_indices)}
        self.assertTrue(all(prompt_by_local[left] == prompt_by_local[right] for left, right in zip(matched.left_rows, matched.right_rows)))
        self.assertTrue(all(prompt_by_local[left] != prompt_by_local[right] for left, right in zip(cross.left_rows, cross.right_rows)))
        logits = torch.zeros(36, 18, dtype=torch.float64)
        t, u = step.prompt_ids
        for local_row, global_row in enumerate(step.row_indices):
            prompt = str(frame.iloc[global_row].prompt_id)
            logits[local_row, 0] = 1.0 if prompt == t else -1.0 if prompt == u else 0.0
        labels = [frame.iloc[row].label for row in step.row_indices]
        m_loss = step_objective(logits, labels, plan.row_weights, frame=frame, step=step, arm="M", n_steps=111)
        x_loss = step_objective(logits, labels, plan.row_weights, frame=frame, step=step, arm="X", n_steps=111)
        self.assertNotAlmostEqual(float(m_loss), float(x_loss), places=7)

    def test_groupwise_backward_matches_complete_block_gradient(self):
        frame = _fit_frame()
        plan = build_epoch_plan(frame, seed=20261208, excluded_folds=(0,), epoch=0)
        step = next(item for item in plan.steps if item.kind == "official_pair")
        labels = [frame.iloc[row].label for row in step.row_indices]
        positions = group_microbatch_positions(labels)
        self.assertEqual(tuple(len(value) for value in positions), (14, 8, 14))
        values = torch.randn(36, 18, dtype=torch.float32, generator=torch.Generator().manual_seed(91))
        full = values.clone().requires_grad_(True)
        objective = step_objective(full, labels, plan.row_weights, frame=frame, step=step, arm="M", n_steps=111)
        objective.backward()
        full_grad = full.grad.detach().clone()
        accumulated = values.clone().requires_grad_(True)
        parts = step_group_losses(accumulated, labels, plan.row_weights, frame=frame, step=step,
                                  arm="M", n_steps=111)
        for position, part in enumerate(parts):
            part.backward(retain_graph=position < len(parts) - 1)
        torch.testing.assert_close(accumulated.grad, full_grad, atol=1e-6, rtol=1e-5)
        microbatched = values.clone().requires_grad_(True)
        for group_name, group_pos in zip(("G0", "G1", "G2"), positions):
            group_ix = torch.as_tensor(group_pos, dtype=torch.long)
            group_labels = [labels[int(index)] for index in group_pos]
            group_loss = step_microbatch_objective(
                microbatched.index_select(0, group_ix), group_labels, plan.row_weights,
                frame=frame, step=step, arm="M", n_steps=111,
                group_name=group_name, group_positions=group_pos,
            )
            group_loss.backward()
        torch.testing.assert_close(microbatched.grad, full_grad, atol=1e-6, rtol=1e-5)

        inputs = torch.randn(36, 5, dtype=torch.float32, generator=torch.Generator().manual_seed(23))
        weight = torch.randn(5, 18, dtype=torch.float32, generator=torch.Generator().manual_seed(24))
        bias = torch.randn(18, dtype=torch.float32, generator=torch.Generator().manual_seed(25))
        macro_weight = weight.clone().requires_grad_(True)
        macro_bias = bias.clone().requires_grad_(True)
        macro_logits = inputs @ macro_weight + macro_bias
        step_objective(macro_logits, labels, plan.row_weights, frame=frame, step=step,
                       arm="M", n_steps=111).backward()
        micro_weight = weight.clone().requires_grad_(True)
        micro_bias = bias.clone().requires_grad_(True)
        for group_name, group_pos in zip(("G0", "G1", "G2"), positions):
            group_ix = torch.as_tensor(group_pos, dtype=torch.long)
            group_logits = inputs.index_select(0, group_ix) @ micro_weight + micro_bias
            group_loss = step_microbatch_objective(
                group_logits, [labels[int(index)] for index in group_pos], plan.row_weights,
                frame=frame, step=step, arm="M", n_steps=111,
                group_name=group_name, group_positions=group_pos,
            )
            group_loss.backward()
        torch.testing.assert_close(micro_weight.grad, macro_weight.grad, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(micro_bias.grad, macro_bias.grad, atol=1e-6, rtol=1e-5)

        features = torch.randn(36, 12, dtype=torch.float32, generator=torch.Generator().manual_seed(91)).requires_grad_(True)
        sc_logits = values.clone().requires_grad_(True)
        sc_total = step_objective(sc_logits, labels, plan.row_weights, frame=frame, step=step,
                                  arm="SC", n_steps=111, auxiliary="sc", features=features)
        sc_total.backward()
        sc_grad = sc_logits.grad.detach().clone()
        sc_feature_grad = features.grad.detach().clone()
        micro_logits = values.clone().requires_grad_(True)
        micro_features = features.detach().clone().requires_grad_(True)
        for group_name, group_pos in zip(("G0", "G1", "G2"), positions):
            group_ix = torch.as_tensor(group_pos, dtype=torch.long)
            group_loss = step_microbatch_objective(
                micro_logits.index_select(0, group_ix), [labels[int(index)] for index in group_pos],
                plan.row_weights, frame=frame, step=step, arm="SC", n_steps=111,
                group_name=group_name, group_positions=group_pos, auxiliary="sc",
                features=micro_features.index_select(0, group_ix),
            )
            group_loss.backward()
        torch.testing.assert_close(micro_logits.grad, sc_grad, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(micro_features.grad, sc_feature_grad, atol=1e-6, rtol=1e-5)

    def test_epoch_mean_step_loss_equals_full_sum_objective_without_renormalizing(self):
        frame = _fit_frame()
        plan = build_epoch_plan(frame, seed=20261207, excluded_folds=(0,), epoch=2)
        rng = torch.Generator().manual_seed(404)
        scaled_sum = torch.zeros((), dtype=torch.float64)
        raw_sum = torch.zeros((), dtype=torch.float64)
        for step in plan.steps:
            logits = torch.randn(len(step.row_indices), 18, generator=rng, dtype=torch.float32)
            labels = [frame.iloc[row].label for row in step.row_indices]
            scaled_sum += step_objective(logits, labels, plan.row_weights, frame=frame,
                                         step=step, arm="M", n_steps=plan.n_steps).double()
            raw_sum += step_objective(logits, labels, plan.row_weights, frame=frame,
                                      step=step, arm="M", n_steps=1).double()
        # CE and row-weight reductions remain FP32; tolerate their roundoff
        # while checking the exact per-step epoch scaling contract.
        torch.testing.assert_close(scaled_sum / plan.n_steps, raw_sum, atol=1e-6, rtol=1e-7)

    def test_supervised_contrastive_group_has_one_positive_per_anchor(self):
        features = torch.randn(8, 16, requires_grad=True)
        labels = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
        prompts = ["t"] * 4 + ["u"] * 4
        loss = supervised_contrastive_loss(features, labels, prompts)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())


class ModelTests(unittest.TestCase):
    @staticmethod
    def _meta_backbone():
        class StableDropout(nn.Module):
            def __init__(self):
                super().__init__()
                self.drop_prob = 0.1

        root = nn.Module()
        root.config = types.SimpleNamespace(hidden_size=1024)
        root.encoder = nn.Module()
        root.encoder.layer = nn.ModuleList()
        for _ in range(24):
            block = nn.Module()
            block.attention = nn.Module()
            block.attention.self = nn.Module()
            block.attention.self.query_proj = nn.Linear(1024, 1024, device="meta")
            block.attention.self.value_proj = nn.Linear(1024, 1024, device="meta")
            block.dropout = nn.Dropout(0.1)
            block.stable_dropout = StableDropout()
            root.encoder.layer.append(block)
        return root

    def test_exact_adapter_targets_counts_and_zero_step_identity(self):
        backbone = self._meta_backbone()
        targets = find_r11_lora_targets(backbone)
        self.assertEqual(len(targets), 24)
        self.assertTrue(all(any(f"layer.{layer}." in path for layer in range(12, 24)) for path in targets))
        self.assertEqual(len(set(targets)), 24)
        self.assertEqual(len(inject_r11_lora(backbone)), 24)
        self.assertEqual(sum(p.numel() for p in backbone.parameters() if p.requires_grad), LORA_PARAMETER_COUNT)
        self.assertTrue(all(module.p == 0.0 for module in backbone.modules() if isinstance(module, nn.Dropout)))
        self.assertTrue(all(module.drop_prob == 0.0 for module in backbone.modules() if module.__class__.__name__ == "StableDropout"))
        small = LoRALinear(nn.Linear(4, 3, bias=True))
        sample = torch.randn(5, 4)
        self.assertEqual(small.zero_step_identity_error(sample), 0.0)
        self.assertEqual(LORA_PARAMETER_COUNT, 393216)

    def test_second_update_has_nonzero_A_gradient_and_frozen_base(self):
        layer = LoRALinear(nn.Linear(4, 4, bias=False))
        sample = torch.tensor([[0.5, -1.0, 2.0, 0.25], [1.0, 0.2, -0.4, 2.0]])
        first = layer(sample).square().sum()
        first.backward()
        self.assertGreater(float(layer.lora_B.grad.abs().sum()), 0.0)
        self.assertTrue(layer.lora_A.grad is None or torch.count_nonzero(layer.lora_A.grad) == 0)
        with torch.no_grad():
            layer.lora_B.add_(0.02)
        layer.zero_grad(set_to_none=True)
        layer(sample).square().sum().backward()
        self.assertGreater(float(layer.lora_A.grad.abs().sum()), 0.0)
        self.assertTrue(all(parameter.grad is None for parameter in layer.base_layer.parameters()))

    def test_pooling_special_exclusion_population_std_and_empty_fallback(self):
        hidden = torch.zeros(2, 4, 1024, dtype=torch.float32)
        hidden[0, 1, :] = 2.0
        hidden[0, 2, :] = 4.0
        hidden[1, 0, :] = 7.0
        attention = torch.tensor([[1, 1, 1, 1], [1, 0, 0, 0]])
        special = torch.tensor([[1, 0, 0, 1], [1, 0, 0, 0]])
        pooled = pool_final_hidden(hidden, attention, special)
        torch.testing.assert_close(pooled[0, :1024], torch.full((1024,), 3.0))
        expected_std = torch.sqrt(torch.tensor(1.0 + 1e-6))
        torch.testing.assert_close(pooled[0, 1024:], torch.full((1024,), expected_std))
        torch.testing.assert_close(pooled[1, :1024], torch.full((1024,), 7.0))
        torch.testing.assert_close(pooled[1, 1024:], torch.zeros(1024))

    def test_tokenizer_right_truncates_at_512_and_records_rate(self):
        class FakeTokenizer:
            truncation_side = "left"

            def __call__(self, texts, *, truncation=False, max_length=None, padding=False,
                         return_tensors=None, return_special_tokens_mask=False, add_special_tokens=True):
                if isinstance(texts, str):
                    ids = [101] + [7] * len(texts) + [102]
                    return {"input_ids": ids}
                rows = [[101] + [7] * len(text) + [102] for text in texts]
                if truncation:
                    rows = [row[:max_length] for row in rows]
                width = max(len(row) for row in rows)
                ids = torch.zeros((len(rows), width), dtype=torch.long)
                mask = torch.zeros_like(ids)
                special = torch.zeros_like(ids)
                for row_ix, row in enumerate(rows):
                    ids[row_ix, :len(row)] = torch.tensor(row)
                    mask[row_ix, :len(row)] = 1
                    special[row_ix, 0] = 1
                    special[row_ix, len(row) - 1] = 1
                return {"input_ids": ids, "attention_mask": mask, "special_tokens_mask": special}

        tokenizer = FakeTokenizer()
        batch = tokenize_texts(tokenizer, ["short", "x" * 600])
        self.assertEqual(tokenizer.truncation_side, "right")
        self.assertAlmostEqual(batch.truncation_rate, 0.5)
        self.assertLessEqual(batch.input_ids.shape[1], 512)
        self.assertEqual(int(batch.input_ids[1, 0]), 101)

    def test_head_parameter_count_and_batch_shuffle_duplicate_invariance(self):
        class FakeBackbone(nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = nn.Parameter(torch.zeros(1), requires_grad=False)
                self.config = types.SimpleNamespace(hidden_size=1024)

            def forward(self, input_ids, attention_mask):
                hidden = input_ids.float().unsqueeze(-1).expand(-1, -1, 1024) / 10.0
                return types.SimpleNamespace(last_hidden_state=hidden)

        model = DebertaAttributionModel(backbone=FakeBackbone(), verify_backbone=False).eval()
        self.assertEqual(head_parameter_count(model), 36882)
        ids = torch.tensor([[101, 5, 9, 102]])
        mask = torch.ones_like(ids)
        special = torch.tensor([[1, 0, 0, 1]])
        single = model(ids, mask, special)
        batch_ids = torch.tensor([[101, 5, 9, 102, 0, 0], [101, 3, 4, 5, 102, 0], [101, 5, 9, 102, 0, 0]])
        batch_mask = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 0, 0]])
        batch_special = torch.tensor([[1, 0, 0, 1, 0, 0], [1, 0, 0, 0, 1, 0], [1, 0, 0, 1, 0, 0]])
        batched = model(batch_ids, batch_mask, batch_special)
        torch.testing.assert_close(single[0], batched[0], atol=2e-6, rtol=0)
        torch.testing.assert_close(single[0], batched[2], atol=2e-6, rtol=0)
        reordered = model(batch_ids[[1, 0]], batch_mask[[1, 0]], batch_special[[1, 0]])
        torch.testing.assert_close(single[0], reordered[1], atol=2e-6, rtol=0)


if __name__ == "__main__":
    unittest.main()
