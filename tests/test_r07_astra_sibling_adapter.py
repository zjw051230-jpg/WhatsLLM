"""Fast CPU-only tests for the R07-SR architecture and safety-critical helpers."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from whatsllm.experiments.r07.astra_sibling_adapter import (
    AstraSiblingModel,
    FAMILY_CLASS_INDICES,
    LABELS,
    LABEL_TO_IDX,
    absolute_complete_ce_loss,
    _softmax_np,
    apply_sibling_residual,
    build_prompt_groups,
    build_optimizer_update_schedule,
    compute_equal_class_d2_weights,
    find_lora_targets,
    group_training_loss,
    inject_lora,
    load_adapter_head,
    mass_preserving_logits,
    pc_cfe_loss,
    predict_single_passages,
    save_adapter_head,
    verify_two_pass_gradient_parity,
)
from whatsllm.experiments.r07.common import FAMILY_MEMBERS


class MockAttention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return torch.tanh(self.query_proj(x) + self.value_proj(x))


class MockBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.attention = MockAttention(hidden_size)
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.norm(x + self.attention(x))


class MockEncoder(nn.Module):
    def __init__(self, hidden_size: int, block_count: int = 10):
        super().__init__()
        self.layer = nn.ModuleList([MockBlock(hidden_size) for _ in range(block_count)])

    def forward(self, x: Tensor) -> Tensor:
        for block in self.layer:
            x = block(x)
        return x


class MockTransformer(nn.Module):
    def __init__(self, vocab_size: int = 64, hidden_size: int = 12, block_count: int = 10):
        super().__init__()
        self.embeddings = nn.Embedding(vocab_size, hidden_size)
        self.encoder = MockEncoder(hidden_size, block_count)
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ) -> SimpleNamespace:
        hidden = self.encoder(self.embeddings(input_ids))
        return SimpleNamespace(last_hidden_state=hidden, hidden_states=(hidden,))


class DropoutProbe(nn.Module):
    """Small active-dropout model whose rows use identical cached RNG replay."""

    def __init__(self, feature_size: int = 7):
        super().__init__()
        self.dropout = nn.Dropout(p=0.35)
        self.flat = nn.Linear(feature_size, len(LABELS))
        self.residual = nn.Linear(feature_size, len(LABELS))

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        hidden = self.dropout(features)
        z = self.flat(hidden)
        raw = self.residual(hidden)
        _, u = apply_sibling_residual(z, raw)
        return z, u


def make_frame() -> pd.DataFrame:
    rows = []
    families = {family: tuple(LABEL_TO_IDX[label] for label in members) for family, members in FAMILY_MEMBERS.items()}
    openai = set(families["openai"])
    partial = [index for index in range(len(LABELS)) if index not in openai]
    groups = [
        ("official", f"official::{n}", list(range(len(LABELS)))) for n in range(3)
    ]
    groups.extend(("p1", f"p1::{n}", partial) for n in range(2))
    groups.extend(("p2", f"p2::{n}", partial) for n in range(2))
    row_id = 0
    for source, key, class_ids in groups:
        for class_idx in class_ids:
            rows.append(
                {
                    "id": f"row-{row_id}",
                    "prompt_key": key,
                    "prompt_id": key.split("::", 1)[-1],
                    "source_group": source,
                    "model": LABELS[class_idx],
                }
            )
            row_id += 1
    return pd.DataFrame(rows)


class AstraSiblingAdapterTests(unittest.TestCase):
    def test_zero_residual_initialization_is_flat_identity(self) -> None:
        torch.manual_seed(21)
        z = torch.randn(23, len(LABELS), dtype=torch.float32)
        zero_r = torch.zeros_like(z)
        ell = mass_preserving_logits(z, zero_r)
        self.assertTrue(torch.equal(ell, z))

    def test_family_probability_mass_is_preserved_for_all_six_families_fp64(self) -> None:
        torch.manual_seed(9)
        z = torch.randn(37, len(LABELS), dtype=torch.float64)
        residual = torch.randn_like(z)
        ell, _ = apply_sibling_residual(z, residual)
        flat_probs = torch.softmax(z, dim=-1)
        sibling_probs = torch.softmax(ell, dim=-1)
        self.assertEqual(len(FAMILY_CLASS_INDICES), 6)
        for family, class_ids in FAMILY_CLASS_INDICES.items():
            idx = torch.tensor(class_ids, dtype=torch.long)
            flat_mass = flat_probs.index_select(1, idx).sum(dim=1)
            sibling_mass = sibling_probs.index_select(1, idx).sum(dim=1)
            self.assertLess(float((flat_mass - sibling_mass).abs().max()), 1e-12, family)

    def test_missing_p2_classes_have_zero_direct_pc_cfe_gradient(self) -> None:
        torch.manual_seed(4)
        openai_indices = set(FAMILY_CLASS_INDICES["openai"])
        present = [index for index in range(len(LABELS)) if index not in openai_indices]
        labels = torch.tensor(present, dtype=torch.long)
        z = torch.randn(len(present), len(LABELS), requires_grad=True)
        u = torch.randn(len(present), len(LABELS), requires_grad=True)
        zero_abs_weights = torch.zeros(len(present))
        pc_weights = torch.full((len(present),), 1.0 / len(present))
        loss = group_training_loss(
            z,
            u,
            labels,
            present,
            absolute_row_weights=zero_abs_weights,
            conditional_row_weights=pc_weights,
        )
        loss.backward()
        self.assertTrue(torch.equal(z.grad, torch.zeros_like(z.grad)))
        absent_idx = torch.tensor(sorted(openai_indices), dtype=torch.long)
        self.assertTrue(torch.equal(u.grad.index_select(1, absent_idx), torch.zeros(len(present), len(absent_idx))))
        self.assertGreater(float(u.grad.abs().sum()), 0.0)

    def test_two_pass_gradient_cache_matches_full_group_with_dropout(self) -> None:
        torch.manual_seed(11)
        model = DropoutProbe()
        model.train()
        features = torch.randn(8, 7)
        labels = torch.arange(8, dtype=torch.long)
        classes = tuple(range(8))
        abs_weights = torch.full((8,), 1.0 / 8.0)
        pc_weights = torch.full((8,), 1.0 / 8.0)

        def loss_fn(z: Tensor, u: Tensor) -> Tensor:
            return group_training_loss(
                z,
                u,
                labels,
                classes,
                absolute_row_weights=abs_weights,
                conditional_row_weights=pc_weights,
            )

        microbatches = [
            {"features": features[:2]},
            {"features": features[2:5]},
            {"features": features[5:]},
        ]
        result = verify_two_pass_gradient_parity(model, microbatches, loss_fn, seed=771, tolerance=1e-5)
        self.assertLess(result["max_abs_gradient_diff"], 1e-5)

        def absolute_loss(z: Tensor, u: Tensor) -> Tensor:
            return absolute_complete_ce_loss(z, u, labels, abs_weights)

        def conditional_loss(_z: Tensor, u: Tensor) -> Tensor:
            return 0.5 * pc_cfe_loss(u, labels, classes, pc_weights)

        abs_result = verify_two_pass_gradient_parity(
            model, microbatches, absolute_loss, seed=772, tolerance=1e-5
        )
        pc_result = verify_two_pass_gradient_parity(
            model, microbatches, conditional_loss, seed=773, tolerance=1e-5
        )
        self.assertLess(abs_result["max_abs_gradient_diff"], 1e-5)
        self.assertLess(pc_result["max_abs_gradient_diff"], 1e-5)

    def test_shuffled_groups_preserve_support_weights_and_derange_rows(self) -> None:
        frame = make_frame()
        true_groups, shuffled_groups, immovable = build_prompt_groups(frame, arm="shuffled", seed=20261207)
        self.assertEqual(immovable, [])
        true_by_key = {group.key: group for group in true_groups}
        shuffled_by_key = {group.key: group for group in shuffled_groups}
        self.assertEqual(set(true_by_key), set(shuffled_by_key))
        for key, true_group in true_by_key.items():
            shuffled = shuffled_by_key[key]
            self.assertEqual(len(shuffled.row_indices), len(true_group.row_indices))
            self.assertEqual(shuffled.class_indices, true_group.class_indices)
            source_ids = frame.iloc[list(shuffled.row_indices)]["source_group"].unique().tolist()
            self.assertEqual(source_ids, [true_group.source_group])
            if len(true_group.row_indices) > 1:
                actual_prompt_keys = frame.iloc[list(shuffled.row_indices)]["prompt_key"].astype(str)
                self.assertTrue((actual_prompt_keys != key).all(), key)

        labels = frame["model"].astype(str).tolist()
        sources = frame["source_group"].astype(str).tolist()
        weights = compute_equal_class_d2_weights(labels, sources)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        by_class_source: dict[tuple[str, str], float] = {}
        for label, source, weight in zip(labels, sources, weights):
            key = (label, "official" if source == "official" else "external")
            by_class_source[key] = by_class_source.get(key, 0.0) + float(weight)
        # Group permutation never changes row-level labels or source masses.
        self.assertEqual(weights.tolist(), compute_equal_class_d2_weights(labels, sources).tolist())
        true_mass_by_source = {
            source: float(weights[frame["source_group"].to_numpy() == source].sum())
            for source in set(sources)
        }
        shuffled_mass_by_source: dict[str, float] = {}
        for group in shuffled_groups:
            group_mass = float(weights[np.asarray(group.row_indices, dtype=np.int64)].sum())
            shuffled_mass_by_source[group.source_group] = (
                shuffled_mass_by_source.get(group.source_group, 0.0) + group_mass
            )
        self.assertEqual(set(true_mass_by_source), set(shuffled_mass_by_source))
        for source in true_mass_by_source:
            self.assertAlmostEqual(true_mass_by_source[source], shuffled_mass_by_source[source], places=12)
        for label in LABELS:
            off = by_class_source.get((label, "official"), 0.0)
            ext = by_class_source.get((label, "external"), 0.0)
            if off and ext:
                self.assertAlmostEqual(off / ext, 2.0, places=12)

    def test_arm_schedules_keep_identical_true_ce_rows_and_shuffle_only_pc_groups(self) -> None:
        frame = make_frame()
        true_matched, pc_matched, _ = build_prompt_groups(frame, arm="matched", seed=33)
        true_shuffled, pc_shuffled, _ = build_prompt_groups(frame, arm="shuffled", seed=33)
        self.assertEqual(
            [group.row_indices for group in true_matched],
            [group.row_indices for group in true_shuffled],
        )
        complete_eligible = np.zeros(len(frame), dtype=bool)
        for group in true_matched:
            if group.source_group in ("official", "p1") and len(group.class_indices) == len(LABELS):
                complete_eligible[np.asarray(group.row_indices, dtype=np.int64)] = True

        matched_updates = build_optimizer_update_schedule(
            true_matched,
            pc_matched,
            seed=20261219,
            absolute_eligible=complete_eligible,
        )
        shuffled_updates = build_optimizer_update_schedule(
            true_shuffled,
            pc_shuffled,
            seed=20261219,
            absolute_eligible=complete_eligible,
        )
        self.assertEqual(len(matched_updates), len(shuffled_updates))
        pc_membership_differs = False
        for matched, shuffled in zip(matched_updates, shuffled_updates):
            self.assertEqual(matched.group_keys, shuffled.group_keys)
            self.assertEqual(matched.absolute_row_groups, shuffled.absolute_row_groups)
            self.assertTrue(
                all(
                    frame.iloc[row]["source_group"] != "p2"
                    for row_group in matched.absolute_row_groups
                    for row in row_group
                )
            )
            if matched.conditional_row_groups != shuffled.conditional_row_groups:
                pc_membership_differs = True
        self.assertTrue(pc_membership_differs)

    def test_lora_target_discovery_and_safetensors_cold_reload_order_parity(self) -> None:
        torch.manual_seed(100)
        base = MockTransformer()
        raw_base_state = copy.deepcopy(base.state_dict())
        target_paths = find_lora_targets(base, "deberta")
        self.assertEqual(len(target_paths), 16)
        self.assertEqual(len({path.split(".")[2] for path in target_paths}), 8)
        injected = inject_lora(base, "deberta")
        self.assertEqual(injected, tuple(target_paths))
        model = AstraSiblingModel(base, 12, backbone_kind="deberta", lora_targets=injected)
        model.eval()
        rows = [[1, 4, 8, 3], [5, 2], [9, 7, 6]]
        baseline = predict_single_passages(
            model, rows, pad_id=0, device=torch.device("cpu"), use_sibling_residual=True
        )
        baseline_off = predict_single_passages(
            model, rows, pad_id=0, device=torch.device("cpu"), use_sibling_residual=False
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "adapter_head.safetensors"
            save_adapter_head(model, path)
            self.assertTrue(path.is_file())
            self.assertEqual(path.suffix, ".safetensors")
            new_base = MockTransformer()
            new_base.load_state_dict(raw_base_state)
            new_targets = inject_lora(new_base, "deberta")
            cold = AstraSiblingModel(new_base, 12, backbone_kind="deberta", lora_targets=new_targets)
            load_adapter_head(cold, path)
            cold.eval()
            reloaded = predict_single_passages(
                cold, rows, pad_id=0, device=torch.device("cpu"), use_sibling_residual=True
            )
            reloaded_off = predict_single_passages(
                cold, rows, pad_id=0, device=torch.device("cpu"), use_sibling_residual=False
            )
            reverse = predict_single_passages(
                cold, list(reversed(rows)), pad_id=0, device=torch.device("cpu"), use_sibling_residual=True
            )[::-1]
        self.assertLess(float(np.max(np.abs(baseline - reloaded))), 1e-5)
        self.assertLess(float(np.max(np.abs(baseline_off - reloaded_off))), 1e-5)
        self.assertTrue(np.array_equal(baseline.argmax(axis=1), reloaded.argmax(axis=1)))
        self.assertTrue(np.array_equal(reloaded.argmax(axis=1), reverse.argmax(axis=1)))
        self.assertTrue(np.allclose(_softmax_np(np.log(np.clip(reloaded, 1e-15, 1.0))), reloaded, atol=1e-10))


if __name__ == "__main__":
    unittest.main()
