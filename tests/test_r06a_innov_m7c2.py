"""Tiny synthetic offline checks for the M7C-2 streamed score-gradient path."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from whatsllm.schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from whatsllm.experiments.r06a.m7c1_shared_trunk import SharedTrunkValueAdapter
from whatsllm.experiments.r06a.modal_r06a_innov_m7c2 import (
    _TinyCausalExecutor,
    _TinyCausalLM,
    m7c2_adapter_regularization,
    streamed_m7c2_step_or_loss,
)


class M7C2StreamedGradientTests(unittest.TestCase):
    def test_streamed_scores_loss_and_adapter_gradients_match_dense_reference(self) -> None:
        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        old_threads = torch.get_num_threads()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.set_num_threads(1)
        try:
            torch.manual_seed(61210)
            model = _TinyCausalLM(vocab_size=64, hidden_size=32, value_size=16).float().eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            adapter = SharedTrunkValueAdapter(
                conditions=CANONICAL_LABELS,
                families=[LABEL_TO_FAMILY[label] for label in CANONICAL_LABELS],
                in_features=32,
                out_features=16,
                rank=4,
                alpha=4.0,
            ).float()
            with torch.no_grad():
                adapter.A.normal_(0.0, 0.08)
                adapter.family_means.normal_(0.0, 0.025)
                for contrast in adapter.contrast_parameters:
                    contrast.normal_(0.0, 0.025)
            executor = _TinyCausalExecutor(model, adapter)
            input_ids = torch.tensor(
                [
                    [1, 3, 4, 5, 6, 7, 8, 9, 10],
                    [1, 11, 0, 0, 0, 0, 0, 0, 0],
                ],
                dtype=torch.long,
            )
            attention_mask = torch.tensor(
                [
                    [1, 1, 1, 1, 1, 1, 1, 1, 1],
                    [1, 1, 0, 0, 0, 0, 0, 0, 0],
                ],
                dtype=torch.long,
            )
            labels = torch.tensor([2, 17], dtype=torch.long)
            weights = torch.tensor([1.25, 0.75], dtype=torch.float32)
            update_passages = 2

            target_ids = input_ids[:, 1:]
            target_mask = attention_mask[:, 1:].bool()
            lengths = target_mask.sum(dim=1).float()
            with torch.no_grad():
                trunk, args, kwargs = executor.capture_trunk(input_ids, attention_mask)
            dense_score_rows = []
            for condition in range(len(CANONICAL_LABELS)):
                normalized = executor.run_final(trunk, args, kwargs, condition, mode="full")
                logits = model.lm_head(normalized[:, :-1, :].float())
                target_log_probability = F.log_softmax(logits, dim=-1).gather(
                    -1, target_ids.unsqueeze(-1)
                ).squeeze(-1)
                score = (target_log_probability * target_mask.float()).sum(dim=1) / lengths
                dense_score_rows.append(score)
            dense_scores = torch.stack(dense_score_rows, dim=1)
            centered = dense_scores - dense_scores.mean(dim=1, keepdim=True)
            per_row_ce = -F.log_softmax(centered / 0.05, dim=1).gather(
                1, labels[:, None]
            ).squeeze(1)
            per_row_anchor = -0.05 * dense_scores.gather(1, labels[:, None]).squeeze(1)
            dense_data_loss = ((weights / update_passages) * (per_row_ce + per_row_anchor)).sum()
            dense_total_loss = dense_data_loss + m7c2_adapter_regularization(adapter)
            dense_total_loss.backward()
            dense_gradients = {
                "A": adapter.A.grad.detach().clone(),
                "family_means": adapter.family_means.grad.detach().clone(),
                "contrasts": [parameter.grad.detach().clone() for parameter in adapter.contrast_parameters],
            }
            dense_total_value = float(dense_total_loss.detach())
            dense_score_value = dense_scores.detach().clone()

            adapter.zero_grad(set_to_none=True)
            streamed = streamed_m7c2_step_or_loss(
                executor,
                input_ids,
                attention_mask,
                labels,
                weights,
                update_passages,
                objective="discriminative",
                backward=True,
                tau=0.05,
                anchor_lambda=0.05,
                condition_group_size=3,
                position_tile_size=4,
            )
            streamed_regularizer = m7c2_adapter_regularization(adapter)
            streamed_regularizer.backward()
            streamed_total_value = float((streamed["loss"] + streamed_regularizer).detach())

            torch.testing.assert_close(streamed["scores"], dense_score_value, atol=1e-5, rtol=1e-4)
            self.assertAlmostEqual(streamed_total_value, dense_total_value, delta=1e-5)
            torch.testing.assert_close(adapter.A.grad, dense_gradients["A"], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(
                adapter.family_means.grad, dense_gradients["family_means"], atol=1e-5, rtol=1e-4
            )
            self.assertEqual(len(adapter.contrast_parameters), len(dense_gradients["contrasts"]))
            for actual, expected in zip(adapter.contrast_parameters, dense_gradients["contrasts"]):
                torch.testing.assert_close(actual.grad, expected, atol=1e-5, rtol=1e-4)

            self.assertEqual(int(streamed["token_counts"][1]), 1)
            self.assertLess(adapter.family_sum_max_abs(), 1e-6)
            probabilities_raw = torch.softmax(dense_score_value / 0.05, dim=1)
            probabilities_centered = torch.softmax(centered.detach() / 0.05, dim=1)
            torch.testing.assert_close(probabilities_raw, probabilities_centered, atol=1e-6, rtol=0)
            self.assertTrue(np.isfinite(streamed_total_value))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32
            torch.set_num_threads(old_threads)


if __name__ == "__main__":
    unittest.main()
