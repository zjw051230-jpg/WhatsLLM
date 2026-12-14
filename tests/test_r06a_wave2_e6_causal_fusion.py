"""Offline, synthetic contracts for NTL-R06A Wave-2 E6."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timedelta, timezone
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r06a import modal_r06a_wave2_e6_causal_fusion as e6


class TinyBlock(nn.Module):
    def __init__(self, hidden: int = 8, intermediate: int = 16):
        super().__init__()
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.self_attn.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp = nn.Module()
        self.mlp.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.mlp.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.mlp.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, hidden: torch.Tensor) -> tuple[torch.Tensor]:
        attention = torch.tanh(self.self_attn.q_proj(hidden) + self.self_attn.k_proj(hidden) + self.self_attn.v_proj(hidden))
        hidden = hidden + self.self_attn.o_proj(attention)
        feedforward = torch.nn.functional.silu(self.mlp.gate_proj(hidden)) * self.mlp.up_proj(hidden)
        return (hidden + self.mlp.down_proj(feedforward),)


class TinyCausalLM(nn.Module):
    """Small random causal-style model with the exact seven linear paths."""

    def __init__(self, layers: int = 13, hidden: int = 8):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden, use_cache=True, output_hidden_states=True)
        self.embed_tokens = nn.Embedding(32, hidden)
        self.layers = nn.ModuleList([TinyBlock(hidden) for _ in range(layers)])
        self.checkpoint_enabled = False
        self.checkpoint_calls = 0

    def gradient_checkpointing_enable(self, *, gradient_checkpointing_kwargs: dict[str, object]) -> None:
        assert gradient_checkpointing_kwargs == {"use_reentrant": False}
        self.checkpoint_enabled = True

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False, return_dict=True):
        hidden = self.embed_tokens(input_ids)
        for block in self.layers:
            if self.checkpoint_enabled and self.training:
                self.checkpoint_calls += 1
                hidden = checkpoint(block, hidden, use_reentrant=False)[0]
            else:
                hidden = block(hidden)[0]
        return SimpleNamespace(last_hidden_state=hidden)


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        if text == "empty":
            return []
        if text.startswith("length:"):
            count = int(text.split(":", 1)[1])
            return list(range(3, 3 + count))
        return [7, 8]


class E6Wave2ContractTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        np.random.seed(11)

    def test_exact_12_by_7_replacements_shapes_and_size_formula(self) -> None:
        model = TinyCausalLM(layers=13).to(dtype=torch.bfloat16)
        formula_before_allocation = e6.adapter_head_size_formula(model)
        names = e6.install_top12_lora(model)
        head = e6.CausalFusionHead(model.config.hidden_size)
        self.assertEqual(len(names), 84)
        self.assertEqual(sum(isinstance(module, e6.LoRALinear) for module in model.modules()), 84)
        self.assertFalse(any(isinstance(module, e6.LoRALinear) for module in model.layers[0].modules()))
        for module in model.layers[-12:].modules():
            if isinstance(module, e6.LoRALinear):
                self.assertEqual(tuple(module.lora_A.shape), (16, module.base_linear.in_features))
                self.assertEqual(tuple(module.lora_B.shape), (module.base_linear.out_features, 16))
                self.assertEqual(module.lora_A.dtype, torch.float32)
                self.assertEqual(module.base_linear.weight.dtype, torch.bfloat16)
                self.assertFalse(module.base_linear.weight.requires_grad)
        self.assertEqual(e6.exact_adapter_head_bytes(model, head), formula_before_allocation)
        self.assertEqual(formula_before_allocation, 4 * e6.trainable_parameter_formula(model, head))

    def test_zero_delta_initial_parity_frozen_gradients_and_checkpointed_fp32_grads(self) -> None:
        model = TinyCausalLM(layers=12).to(dtype=torch.bfloat16)
        model.eval()
        ids = torch.tensor([[1, 2, 3, 4], [2, 3, 4, 5]], dtype=torch.long)
        mask = torch.ones_like(ids, dtype=torch.bool)
        before = e6._capture_last_four(model, ids, mask)
        e6.install_top12_lora(model)
        after = e6._capture_last_four(model, ids, mask)
        for old, new in zip(before, after):
            torch.testing.assert_close(old, new, rtol=0.0, atol=0.0)

        head = e6.CausalFusionHead(model.config.hidden_size)
        model.train()
        head.train()
        logits = head(e6._capture_last_four(model, ids, mask), mask, mask)
        logits.square().mean().backward()
        self.assertGreater(model.checkpoint_calls, 0)
        trainable = e6.trainable_named_parameters(model, head)
        self.assertTrue(trainable)
        self.assertTrue(all(parameter.dtype == torch.float32 for parameter in trainable.values()))
        self.assertTrue(all(parameter.grad is not None and parameter.grad.dtype == torch.float32 for parameter in trainable.values()))
        for name, parameter in model.named_parameters():
            if ".lora_A" not in name and ".lora_B" not in name:
                self.assertFalse(parameter.requires_grad, name)
                self.assertIsNone(parameter.grad, name)

    def test_padding_and_noncontent_last_position_invariance(self) -> None:
        torch.manual_seed(23)
        head = e6.CausalFusionHead(hidden_size=8).eval()
        short = torch.randn(4, 1, 3, 8)
        short_mask = torch.ones((1, 3), dtype=torch.bool)
        expected = head(short, short_mask, short_mask)
        padded = torch.randn(4, 1, 7, 8)
        padded[:, :, :3, :] = short
        padding_mask = torch.tensor([[True, True, True, False, False, False, False]])
        actual = head(padded, padding_mask, padding_mask)
        torch.testing.assert_close(expected, actual, rtol=0.0, atol=1e-6)
        padded[:, :, -1, :] = torch.randn(4, 1, 8) * 1000
        changed_padding = head(padded, padding_mask, padding_mask)
        torch.testing.assert_close(expected, changed_padding, rtol=0.0, atol=1e-6)
        padded[:, :, 2, :] += 0.5
        changed_last_content = head(padded, padding_mask, padding_mask)
        self.assertFalse(torch.allclose(expected, changed_last_content, rtol=0.0, atol=1e-7))

    def test_layer_fusion_and_pool_gates_are_simplex_weights(self) -> None:
        head = e6.CausalFusionHead(hidden_size=8)
        layer = head.layer_mix_weights()
        pool = head.pool_gate_weights()
        self.assertEqual(tuple(layer.shape), (4,))
        self.assertEqual(tuple(pool.shape), (3,))
        self.assertTrue(torch.all(layer >= 0))
        self.assertTrue(torch.all(pool >= 0))
        self.assertAlmostEqual(float(layer.sum().detach()), 1.0, places=7)
        self.assertAlmostEqual(float(pool.sum().detach()), 1.0, places=7)
        torch.testing.assert_close(layer, torch.full((4,), 0.25), rtol=0.0, atol=0.0)
        torch.testing.assert_close(pool, torch.full((3,), 1 / 3), rtol=0.0, atol=1e-7)

    def test_safetensors_export_contains_only_adapters_and_head_and_reloads(self) -> None:
        torch.manual_seed(37)
        source = TinyCausalLM(layers=12)
        frozen_base = {name: value.detach().clone() for name, value in source.state_dict().items()}
        e6.install_top12_lora(source)
        head = e6.CausalFusionHead(8)
        ids = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)
        mask = torch.ones_like(ids, dtype=torch.bool)
        head.eval()
        source.eval()
        before = head(e6._capture_last_four(source, ids, mask), mask, mask)
        payload = e6.export_adapter_head(source, head)
        from safetensors.torch import load

        loaded = load(payload)
        self.assertTrue(loaded)
        self.assertTrue(all(name.startswith(("adapter.", "head.")) for name in loaded))
        self.assertFalse(any("base_linear" in name or "embed_tokens" in name for name in loaded))
        self.assertLessEqual(len(payload), e6.MAX_ADAPTER_ARTIFACT_BYTES)

        restored = TinyCausalLM(layers=12)
        restored.load_state_dict(frozen_base)
        e6.install_top12_lora(restored)
        restored_head = e6.CausalFusionHead(8)
        e6.load_adapter_head_payload(payload, restored, restored_head)
        restored.eval()
        restored_head.eval()
        after = restored_head(e6._capture_last_four(restored, ids, mask), mask, mask)
        torch.testing.assert_close(before, after, rtol=0.0, atol=0.0)

    def test_common_content_length_policy_and_eos_fallback(self) -> None:
        tokenizer = FakeTokenizer()
        self.assertEqual(len(e6.content_token_ids(tokenizer, "length:512", max_length=512)), 512)
        self.assertEqual(len(e6.content_token_ids(tokenizer, "length:512", max_length=320)), 320)
        self.assertEqual(e6.content_token_ids(tokenizer, "empty", max_length=320), [tokenizer.eos_token_id])
        self.assertEqual(e6.content_token_ids(tokenizer, "short", max_length=512), [7, 8])
        lengths = [2, 9, 3, 7, 1, 4]
        first = e6.length_bucketed_order(lengths, seed=20261207, window=4)
        second = e6.length_bucketed_order(lengths, seed=20261207, window=4)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(sorted(first.tolist()), list(range(len(lengths))))

    def test_stage_two_is_official_only(self) -> None:
        stage1 = e6.stage_training_indices(720, 3233, stage=1)
        stage2 = e6.stage_training_indices(720, 3233, stage=2)
        self.assertEqual(len(stage1), 3953)
        self.assertIn(720, stage1)
        self.assertEqual(len(stage2), 720)
        self.assertEqual(stage2.tolist(), list(range(720)))
        self.assertNotIn(720, stage2)

    def test_d2_mass_formula_is_fp64_and_2_to_1(self) -> None:
        labels = list(CANONICAL_LABELS)
        weights = e6.compute_d2_weights(labels, labels)
        self.assertEqual(weights.dtype, np.float64)
        self.assertAlmostEqual(float(weights.sum(dtype=np.float64)), 36.0, places=12)
        for index in range(18):
            self.assertAlmostEqual(float(weights[index] / weights[18 + index]), 2.0, places=12)

    def test_fake_clock_aborts_at_both_registered_caps(self) -> None:
        self.assertEqual(e6.enforce_elapsed_budget(0, 780, clock=lambda: 779, label="fold"), 779)
        with self.assertRaises(e6.TimingBudgetExceeded):
            e6.enforce_elapsed_budget(0, 780, clock=lambda: 780, label="fold")
        self.assertEqual(e6.enforce_elapsed_budget(0, 2550, clock=lambda: 2549, label="chunk"), 2549)
        with self.assertRaises(e6.TimingBudgetExceeded):
            e6.enforce_elapsed_budget(0, 2550, clock=lambda: 2550, label="chunk")

    def test_fake_clock_aborts_before_next_fold_exceeds_remaining_variant_budget(self) -> None:
        self.assertEqual(
            e6.enforce_next_fold_variant_budget(0, 100, 40, clock=lambda: 59), 59,
        )
        with self.assertRaises(e6.TimingBudgetExceeded):
            e6.enforce_next_fold_variant_budget(0, 100, 40, clock=lambda: 60)
        with self.assertRaises(e6.DataContractError):
            e6.enforce_next_fold_variant_budget(0, float("inf"), 40, clock=lambda: 0)

    def test_chunk_forecast_includes_model_load_startup(self) -> None:
        without_startup = e6._admit_chunk(
            folds=[3, 4], fold_seconds=1_000, startup_seconds=0,
            already_charged_gpu_seconds=0,
        )
        with_startup = e6._admit_chunk(
            folds=[3, 4], fold_seconds=1_000, startup_seconds=120,
            already_charged_gpu_seconds=0,
        )
        self.assertTrue(without_startup["admitted"])
        self.assertFalse(with_startup["admitted"])
        self.assertGreater(with_startup["forecast_seconds"], without_startup["forecast_seconds"])
        middle_chunks = e6._admit_chunk(
            folds=[1, 2], fold_seconds=800, startup_seconds=0,
            already_charged_gpu_seconds=0,
        )
        self.assertAlmostEqual(middle_chunks["five_fold_forecast_seconds"], 3_920.0)

    def test_zero_container_poll_uses_fake_clock_and_aborts_if_stuck(self) -> None:
        clock = [0.0]

        class DrainingFunction:
            values = [1, 1, 0]

            def get_current_stats(self):
                runners = self.values.pop(0)
                return SimpleNamespace(num_total_runners=runners, num_running_inputs=0)

        def fake_sleep(seconds: float) -> None:
            clock[0] += seconds

        elapsed = e6._wait_for_zero_active_containers(
            DrainingFunction(), timeout_seconds=2.0, poll_seconds=0.5,
            clock=lambda: clock[0], sleep=fake_sleep,
        )
        self.assertEqual(elapsed, 1.0)

        class StuckFunction:
            def get_current_stats(self):
                return SimpleNamespace(num_total_runners=1, num_running_inputs=0)

        with self.assertRaises(e6.TimingBudgetExceeded):
            e6._wait_for_zero_active_containers(
                StuckFunction(), timeout_seconds=1.0, poll_seconds=0.5,
                clock=lambda: clock[0], sleep=fake_sleep,
            )

    def test_modal_cli_container_drain_check_is_read_only_and_bounded(self) -> None:
        calls = []

        def fake_run(args, **kwargs):
            calls.append((args, kwargs))
            return SimpleNamespace(returncode=0, stdout="[]", stderr="")

        result = e6._check_modal_cli_container_drain(modal_cli="modal", run=fake_run)
        self.assertTrue(result["checked"])
        self.assertEqual(result["status"], "NO_ACTIVE_E6_APP_OR_CONTAINER")
        self.assertEqual(calls[0][0], ["modal", "container", "list", "--json"])
        self.assertGreaterEqual(calls[0][1]["timeout"], 30)
        self.assertEqual(calls[1][0], ["modal", "app", "list", "--json"])
        self.assertGreaterEqual(calls[1][1]["timeout"], 30)

        def fake_active_run(args, **kwargs):
            return SimpleNamespace(
                returncode=0,
                stdout=json.dumps({"containers": [{"app_name": e6.APP_NAME, "id": "synthetic"}]}),
                stderr="",
            )

        with self.assertRaises(e6.TimingBudgetExceeded):
            e6._check_modal_cli_container_drain(modal_cli="modal", run=fake_active_run)

        def fake_active_app_run(args, **kwargs):
            if args[1] == "container":
                payload = []
            else:
                payload = {"apps": [{"name": e6.APP_NAME, "state": "running"}]}
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        with self.assertRaises(e6.TimingBudgetExceeded):
            e6._check_modal_cli_container_drain(modal_cli="modal", run=fake_active_app_run)

        def fake_ephemeral_app_run(args, **kwargs):
            payload = [] if args[1] == "container" else {
                "apps": [{"name": e6.APP_NAME, "state": "ephemeral"}],
            }
            return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")

        ephemeral = e6._check_modal_cli_container_drain(modal_cli="modal", run=fake_ephemeral_app_run)
        self.assertEqual(ephemeral["status"], "EPHEMERAL_CALLER_PENDING_CLI_EXIT")
        self.assertEqual(ephemeral["ephemeral_caller_apps_pending_cli_exit"], 1)
        with self.assertRaises(e6.TimingBudgetExceeded):
            e6._check_modal_cli_container_drain(
                modal_cli="modal", run=fake_ephemeral_app_run, verify_drained=True,
            )

        def fake_app_rows(rows):
            def run_rows(args, **kwargs):
                payload = [] if args[1] == "container" else {"apps": rows}
                return SimpleNamespace(returncode=0, stdout=json.dumps(payload), stderr="")
            return run_rows

        stopped = e6._check_modal_cli_container_drain(
            modal_cli="modal",
            run=fake_app_rows([{"name": e6.APP_NAME, "state": "stopped", "tasks": 0}]),
            verify_drained=True,
        )
        self.assertEqual(stopped["status"], "NO_ACTIVE_E6_APP_OR_CONTAINER")
        for row in (
            {"name": e6.APP_NAME, "state": "ephemeral", "tasks": 0},
            {"name": e6.APP_NAME, "state": "running", "tasks": 0},
            {"name": e6.APP_NAME, "state": "deployed", "tasks": 0},
            {"name": e6.APP_NAME, "state": "stopped", "tasks": 1},
        ):
            with self.subTest(post_exit_row=row), self.assertRaises(e6.TimingBudgetExceeded):
                e6._check_modal_cli_container_drain(
                    modal_cli="modal", run=fake_app_rows([row]), verify_drained=True,
                )

        calls_after_container_failure = []

        def fake_container_failure(args, **kwargs):
            calls_after_container_failure.append(args[1])
            if args[1] == "container":
                return SimpleNamespace(returncode=1, stdout="", stderr="synthetic failure")
            return SimpleNamespace(returncode=0, stdout="[]", stderr="")

        with self.assertRaises(e6.DataContractError):
            e6._check_modal_cli_container_drain(modal_cli="modal", run=fake_container_failure)
        self.assertEqual(calls_after_container_failure, ["container", "app"])

        def fake_timeout_run(args, **kwargs):
            calls.append((args, kwargs))
            raise e6.subprocess.TimeoutExpired(args, kwargs["timeout"])

        calls.clear()
        with self.assertRaises(e6.TimingBudgetExceeded):
            e6._check_modal_cli_container_drain(modal_cli="modal", run=fake_timeout_run)
        self.assertEqual([call[0][1:3] for call in calls], [["container", "list"], ["app", "list"]])

    def test_aggregate_upload_cap_counts_duplicates_and_rejects_cap_edges(self) -> None:
        self.assertEqual(e6.account_upload_bytes([500, 499_999], cap_bytes=500_500), 500_499)
        self.assertEqual(e6.account_upload_bytes([200, 200], cap_bytes=401), 400)
        for total in (e6.CAP_BYTES, e6.CAP_BYTES + 1):
            with self.assertRaises(e6.DataContractError):
                e6.account_upload_bytes([total], cap_bytes=e6.CAP_BYTES)
        self.assertEqual(e6.account_upload_bytes([e6.CAP_BYTES - 1]), e6.CAP_BYTES - 1)

    def test_upload_manifest_counts_every_file_copy_in_both_images(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        manifest = e6.build_upload_manifest(project_root)
        expected_paths = set(e6.UPLOAD_RELATIVE_PATHS) | set(e6.CODE_RELATIVE_PATHS)
        self.assertEqual(len(manifest), 2 * len(expected_paths))
        for mount in ("cpu_image_file", "gpu_image_file"):
            entries = [entry for entry in manifest if entry.mount == mount]
            self.assertEqual({entry.relative_path for entry in entries}, expected_paths)
        self.assertEqual(
            sum(entry.size_bytes for entry in manifest if entry.mount == "cpu_image_file"),
            sum(entry.size_bytes for entry in manifest if entry.mount == "gpu_image_file"),
        )
        self.assertLess(e6.account_upload_bytes(entry.size_bytes for entry in manifest), e6.CAP_BYTES)
        dryrun = e6.dry_run_manifest(project_root)
        self.assertFalse(dryrun["modal_image"]["include_source"])
        self.assertIn("scikit-learn==1.6.1", dryrun["modal_image"]["packages"])
        self.assertIn("sentencepiece==0.2.0", dryrun["modal_image"]["packages"])
        self.assertEqual(dryrun["modal_image"]["pythonpath"], "/root/src:/root/src/whatsllm/experiments/r06a")

    def test_dev_projection_exactly_joins_frozen_split_rows(self) -> None:
        import pandas as pd

        dev = pd.DataFrame({
            "id": ["a", "b"], "prompt_id": ["p1", "p2"], "r06_dev_fold": [0, 4],
        })
        split = pd.DataFrame({"id": ["b", "a"], "prompt_id": ["p2", "p1"], "fold": [4, 0]})
        e6.validate_dev_split_join(dev, split)
        bad_prompt = split.copy()
        bad_prompt.loc[bad_prompt["id"] == "b", "prompt_id"] = "wrong"
        with self.assertRaises(e6.DataContractError):
            e6.validate_dev_split_join(dev, bad_prompt)
        bad_fold = split.copy()
        bad_fold.loc[bad_fold["id"] == "a", "fold"] = 3
        with self.assertRaises(e6.DataContractError):
            e6.validate_dev_split_join(dev, bad_fold)
        with self.assertRaises(e6.DataContractError):
            e6.validate_dev_split_join(dev, split.iloc[:1])

    def test_project_root_resolution_handles_shallow_modal_paths(self) -> None:
        with patch.object(e6, "__file__", "/tmp/e6.py"):
            resolved = e6._resolve_project_root()
        self.assertIsInstance(resolved, Path)

    def test_digest_pinned_wave1_schema_adapters_support_frozen_legacy_layouts(self) -> None:
        import hashlib
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        truth = pd.DataFrame({
            "id": [f"synthetic-{index:02d}" for index in range(18)],
            "prompt_id": [f"prompt-{index // 2:02d}" for index in range(18)],
            "r06_dev_fold": [index % 5 for index in range(18)],
            "model": list(CANONICAL_LABELS),
        })
        probs = np.full((18, 18), 1e-6, dtype=np.float64)
        probs[np.arange(18), np.arange(18)] = 1.0
        probs /= probs.sum(axis=1, keepdims=True)
        cases = (
            ("runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet", "dev_fold", "canonical", True, False),
            ("runs/NTL-R06/R06_D2_modernbert_p1p2_2to1_l4/oof.parquet", "fold", "indexed", True, False),
            ("runs/NTL-R06A/E2a_qwen3_4b_lora_d2_512/oof.parquet", "r06_dev_fold", "canonical", False, False),
            ("runs/NTL-R06A/M7C0_byte_C0/oof.parquet", "dev_fold", "canonical", True, True),
        )
        hashes = {}
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for relative, fold_column, probability_schema, include_pred, quote_metadata in cases:
                target = root / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                frame = truth[["id", "prompt_id", "model"]].copy()
                frame[fold_column] = truth["r06_dev_fold"].to_numpy()
                if probability_schema == "indexed":
                    probability_columns = [f"prob_{index:02d}" for index in range(18)]
                else:
                    probability_columns = [f"prob_{label}" for label in CANONICAL_LABELS]
                for index, column in enumerate(probability_columns):
                    frame[column] = probs[:, index]
                if include_pred:
                    frame["pred_model"] = [CANONICAL_LABELS[index] for index in probs.argmax(axis=1)]
                scope = {
                    **e6._scope_metadata(),
                }
                metadata = {
                    key.encode("ascii"): (json.dumps(value) if quote_metadata else value).encode("utf-8")
                    for key, value in scope.items()
                }
                table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(metadata)
                pq.write_table(table, target)
                hashes[relative] = hashlib.sha256(target.read_bytes()).hexdigest()

            with patch.dict(e6.WAVE1_OOF_SHA256_BY_PATH, hashes):
                for relative, _, _, include_pred, quote_metadata in cases:
                    raw, audit = e6._read_volume_comparator(relative, truth, volume_root=root)
                    np.testing.assert_allclose(raw, probs, rtol=0.0, atol=0.0)
                    self.assertEqual(audit["sha256"], hashes[relative])
                    self.assertEqual(
                        audit["schema_adapter"]["pred_model"],
                        "stored" if include_pred else "derived_from_canonical_probability_argmax",
                    )
                    if quote_metadata:
                        self.assertEqual(audit["arrow_metadata"]["training_scope"], e6.TRAINING_SCOPE)
                        self.assertNotIn("label_order", audit["arrow_metadata"])
                        self.assertNotIn("experiment_id", audit["arrow_metadata"])

            unknown = "runs/NTL-R06A/unregistered/oof.parquet"
            with self.assertRaises(e6.DataContractError):
                e6._read_volume_comparator(unknown, truth, volume_root=root)

            numbered_path = cases[1][0]
            bad_digest = {numbered_path: "0" * 64}
            with patch.dict(e6.WAVE1_OOF_SHA256_BY_PATH, bad_digest):
                with self.assertRaises(e6.DataContractError):
                    e6._read_volume_comparator(numbered_path, truth, volume_root=root)

    def test_credit_dispatch_guard_rejects_nan_and_infinity_inputs(self) -> None:
        now = datetime.now(timezone.utc)
        base = {
            "credit_balance_usd": 100.0,
            "cumulative_real_spend_usd": 0.0,
            "observed_at_utc": now.isoformat(),
            "planned_gpu_seconds": 100.0,
            "planned_cpu_cost_usd": 0.1,
            "now": now,
        }
        for field in ("credit_balance_usd", "cumulative_real_spend_usd", "planned_gpu_seconds", "planned_cpu_cost_usd"):
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(field=field, value=value):
                    invalid = {**base, field: value}
                    with self.assertRaises(e6.DataContractError):
                        e6._credit_dispatch_guard(**invalid)

    def test_dispatch_recheck_deducts_post_observation_ledger_spend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "modal_cost_ledger.json"
            now = datetime.now(timezone.utc)
            observed = now - timedelta(minutes=5)
            e6.append_cost_ledger(
                started_at_utc=(observed - timedelta(minutes=1)).isoformat(),
                completed_at_utc=(observed - timedelta(seconds=1)).isoformat(),
                variant="e6a", max_length=512, gpu_wall_seconds=100_000,
                cpu_wall_seconds=1, status="FAILED", balance_observed_at_utc=observed.isoformat(),
                balance_observation_age_seconds=0, remaining_credit_usd=100,
                ledger_path=ledger_path,
            )
            # Historical rows already reflected by the balance observation are
            # not subtracted a second time.
            allowed = e6._recheck_dispatch_financial_headroom(
                credit_balance_usd=100, cumulative_real_spend_usd=0,
                observed_at_utc=observed.isoformat(), ledger_path=ledger_path,
                local_gpu_seconds=0, local_cpu_seconds=0,
            )
            self.assertLess(allowed["projected_real_cost_usd"], 5.0)

            e6.append_cost_ledger(
                started_at_utc=(observed + timedelta(seconds=1)).isoformat(),
                completed_at_utc=(now - timedelta(seconds=1)).isoformat(),
                variant="e6a", max_length=512, gpu_wall_seconds=100_000,
                cpu_wall_seconds=1, status="FAILED", balance_observed_at_utc=observed.isoformat(),
                balance_observation_age_seconds=0, remaining_credit_usd=100,
                ledger_path=ledger_path,
            )
            with self.assertRaises(e6.DataContractError):
                e6._recheck_dispatch_financial_headroom(
                    credit_balance_usd=100, cumulative_real_spend_usd=0,
                    observed_at_utc=observed.isoformat(),
                    ledger_path=ledger_path, local_gpu_seconds=0, local_cpu_seconds=0,
                )

    def test_cross_track_jobs_and_runs_deduct_e8_cost_once_at_125_multiplier(self) -> None:
        observed = datetime.now(timezone.utc)
        record = {
            "task_id": "e8-synthetic-task",
            "completed_at_utc": (observed + timedelta(seconds=1)).isoformat(),
            "formula_cost_usd": 0.20,
            "estimated_cost_with_15_percent_reserve_usd": 0.25,
            # Explicit reserve means the conservative CPU fallback is not added.
            "cpu_wall_seconds": 999,
        }
        ledger_shapes = (
            {"jobs": [record]},
            {"runs": [record]},
            {"jobs": [record], "runs": [dict(record)]},
        )
        for ledger_value in ledger_shapes:
            with self.subTest(collections=tuple(ledger_value)):
                with tempfile.TemporaryDirectory() as temp_dir:
                    ledger_path = Path(temp_dir) / "modal_cost_ledger.json"
                    ledger_path.write_text(json.dumps(ledger_value), encoding="utf-8")
                    debit = e6._ledger_spend_after_observation_usd(ledger_path, observed.isoformat())
                    self.assertAlmostEqual(debit, 0.3125, places=12)
                    self.assertAlmostEqual(e6._ledger_cumulative_real_spend_usd(ledger_path), 0.3125, places=12)
                    baseline = e6._recheck_dispatch_financial_headroom(
                        credit_balance_usd=100, cumulative_real_spend_usd=0,
                        observed_at_utc=observed.isoformat(), ledger_path=Path(temp_dir) / "empty.json",
                        local_gpu_seconds=0, local_cpu_seconds=0,
                    )
                    charged = e6._recheck_dispatch_financial_headroom(
                        credit_balance_usd=100, cumulative_real_spend_usd=0,
                        observed_at_utc=observed.isoformat(), ledger_path=ledger_path,
                        local_gpu_seconds=0, local_cpu_seconds=0,
                    )
                    self.assertAlmostEqual(
                        baseline["remaining_credit_after_plan_usd"] - charged["remaining_credit_after_plan_usd"],
                        0.3125,
                        places=12,
                    )

    def test_orchestrator_runs_drain_and_debits_ledger_on_initial_failure(self) -> None:
        events: list[str] = []
        remote_functions = {name: object() for name in ("verify", "cache", "audit", "preflight", "chunk", "finalize")}
        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "modal_cost_ledger.json"
            with self.assertRaises(e6.DataContractError):
                e6._orchestrate_e6_campaign(
                    variant="e6a", credit_balance_usd=100, cumulative_real_spend_usd=0,
                    balance_observed_at_utc="not-an-iso-timestamp", remote_functions=remote_functions,
                    cost_ledger_path=ledger_path,
                    container_drain_checker=lambda: events.append("drain") or {"status": "NO_ACTIVE_E6_APP_OR_CONTAINER"},
                )
            self.assertEqual(events, ["drain"])
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(len(ledger["jobs"]), 1)
            self.assertEqual(ledger["jobs"][0]["status"], "FAILED_OR_STOPPED")

    def test_mocked_orchestrator_debits_failed_preflight_and_pulls_before_final_score(self) -> None:
        events: list[str] = []
        budget_snapshots: list[float] = []
        chunk_variant_budgets: list[tuple[float, float]] = []

        class FakeRemote:
            def __init__(self, name, callback):
                self.name = name
                self.callback = callback

            def remote(self, *args, **kwargs):
                events.append(self.name)
                return self.callback(*args, **kwargs)

            def get_current_stats(self):
                return SimpleNamespace(num_total_runners=0, num_running_inputs=0)

        def preflight(variant, max_length, audit_path):
            if max_length == 512:
                raise TimeoutError("synthetic failed probe")
            return {
                "admitted": True, "max_content_tokens": max_length,
                "projected_five_folds_plus_probes_seconds": 100.0,
                "projected_fold_seconds_padded_1_15": 10.0,
                "model_load_seconds": 1.0, "probe_invocation_wall_seconds": 0.01,
                "model_entry": {
                    "repo_id": e6.MODEL_SPECS[variant]["repo_id"],
                    "resolved_commit_sha": "a" * 40, "files": [],
                },
                "input_digests": {"dev_projection": "b" * 64},
                "code_digests": {"runner.py": "c" * 64},
                "invocation_wall_seconds": 0.01,
            }

        def chunk(variant, folds, max_length, attempt_id, config_digest, config,
                  remaining_variant_gpu_seconds, projected_next_fold_seconds):
            chunk_variant_budgets.append((remaining_variant_gpu_seconds, projected_next_fold_seconds))
            fold_reports = [{"fold": fold, "fold_inclusive_seconds": 10.0} for fold in folds]
            return {"fold_reports": fold_reports, "invocation_wall_seconds": 0.01}

        def finalize(variant, attempt_id, config_digest, config, timing, fold_seconds):
            events.append("finalize")
            self.assertEqual(set(fold_seconds), {"0", "1", "2", "3", "4"})
            return {"status": "ALL_FIVE_FOLDS_SEALED", "invocation_wall_seconds": 0.01}

        remote_functions = {
            "verify": FakeRemote("verify", lambda: {"invocation_wall_seconds": 0.01}),
            "cache": FakeRemote("cache", lambda: {"invocation_wall_seconds": 0.01}),
            "audit": FakeRemote("audit", lambda: {
                "audit_path": "/vol/audit.json", "models": {"e6a": {"dev_rows_covered_by_320": True}},
                "invocation_wall_seconds": 0.01,
            }),
            "preflight": FakeRemote("preflight", preflight),
            "chunk": FakeRemote("chunk", chunk),
            "finalize": FakeRemote("finalize", finalize),
        }

        original_recheck = e6._recheck_dispatch_financial_headroom

        def tracked_recheck(**kwargs):
            events.append("budget")
            budget_snapshots.append(float(kwargs["local_gpu_seconds"]))
            return original_recheck(**kwargs)

        with tempfile.TemporaryDirectory() as temp_dir:
            ledger_path = Path(temp_dir) / "modal_cost_ledger.json"

            def puller(*, remote_relative_path, local_attempt_path):
                events.append("pull")
                self.assertIn("/attempt_", remote_relative_path)
                return local_attempt_path

            def local_verifier(path, **kwargs):
                events.append("final_score")
                return {"status": "LOCAL_ARTIFACTS_VERIFIED_AND_RESCORED", "local_attempt_path": str(path)}

            def pull_aggregate(*, remote_relative_path, local_attempt_path):
                events.append("pull_aggregate")
                return []

            with patch.object(e6, "_recheck_dispatch_financial_headroom", side_effect=tracked_recheck):
                result = e6._orchestrate_e6_campaign(
                    variant="e6a", credit_balance_usd=100, cumulative_real_spend_usd=0,
                    balance_observed_at_utc=datetime.now(timezone.utc).isoformat(),
                    remote_functions=remote_functions, cost_ledger_path=ledger_path,
                    artifact_puller=puller, aggregate_artifact_puller=pull_aggregate,
                    local_artifact_verifier=local_verifier,
                    container_drain_checker=lambda: events.append("container_list") or {"status": "NO_ACTIVE_E6_CONTAINER"},
                )

            self.assertEqual(result["status"], "COMPLETED_ALL_FIVE_FOLDS")
            self.assertEqual(result["max_content_tokens"], 320)
            self.assertEqual(events.count("budget"), 6)  # initial gate + every GPU dispatch
            self.assertGreater(budget_snapshots[2], 0.0)  # failed 512 probe was debited before 320 dispatch
            self.assertEqual(len(chunk_variant_budgets), 3)
            self.assertTrue(all(remaining > forecast > 0 for remaining, forecast in chunk_variant_budgets))
            self.assertLess(events.index("pull"), events.index("finalize"))
            self.assertLess(events.index("finalize"), events.index("pull_aggregate"))
            self.assertLess(events.index("pull_aggregate"), events.index("final_score"))
            self.assertLess(events.index("final_score"), events.index("container_list"))
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(len(ledger["jobs"]), 1)
            self.assertGreater(ledger["jobs"][0]["gpu_wall_seconds"], 0.0)
            self.assertIn("remaining_credit_after_plan_usd", ledger["jobs"][0])
            self.assertNotIn("remaining_credit_usd_after_plan", ledger["jobs"][0])

    def test_sealed_volume_attempt_pull_lists_recursively_and_gets_files_individually(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir).resolve()
            with patch.object(e6, "PROJECT_ROOT", project_root):
                (project_root / "runs" / "NTL-R06A" / "W2").mkdir(parents=True)
                for attempt_id, precreate_empty in (("fresh123", False), ("empty123", True)):
                    with self.subTest(precreate_empty=precreate_empty):
                        remote_root = f"runs/NTL-R06A/W2/{'a' * 64}/e6a/attempt_{attempt_id}"
                        entries = {
                            remote_root: [
                                {"filename": f"{remote_root}/outer_0", "type": "dir"},
                                {"filename": f"{remote_root}/root_manifest.json", "type": "file"},
                            ],
                            f"{remote_root}/outer_0": [
                                {"filename": f"{remote_root}/outer_0/deep", "type": "dir"},
                                {"filename": f"{remote_root}/outer_0/fold_report.json", "type": "file"},
                            ],
                            f"{remote_root}/outer_0/deep": [
                                {"filename": f"{remote_root}/outer_0/deep/artifact.bin", "type": "file"},
                            ],
                        }
                        target = project_root / remote_root
                        if precreate_empty:
                            target.mkdir(parents=True)
                        calls: list[list[str]] = []

                        def fake_run(args, **kwargs):
                            calls.append(args)
                            if args[1:4] == ["volume", "ls", "--json"]:
                                return SimpleNamespace(returncode=0, stdout=json.dumps(entries[args[-1]]), stderr="")
                            if args[1:3] == ["volume", "get"]:
                                Path(args[-1]).write_bytes(("downloaded:" + args[-2]).encode())
                                return SimpleNamespace(returncode=0, stdout="", stderr="")
                            raise AssertionError(f"unexpected Modal CLI command: {args}")

                        result = e6._pull_sealed_volume_attempt(
                            remote_relative_path=remote_root, local_attempt_path=target,
                            modal_cli="modal-test", run=fake_run,
                        )
                        self.assertEqual(result, target.resolve())
                        self.assertTrue((target / "root_manifest.json").is_file())
                        self.assertTrue((target / "outer_0" / "fold_report.json").is_file())
                        self.assertTrue((target / "outer_0" / "deep" / "artifact.bin").is_file())
                        self.assertEqual(sum(command[1:3] == ["volume", "get"] for command in calls), 3)
                        self.assertEqual(sum(command[1:4] == ["volume", "ls", "--json"] for command in calls), 3)
                        self.assertTrue(all(
                            command[1:3] != ["volume", "get"] or command[-2] != remote_root
                            for command in calls
                        ))

    def test_sealed_volume_attempt_pull_creates_missing_w2_tree_on_fresh_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir).resolve()
            remote_root = f"runs/NTL-R06A/W2/{'f' * 64}/e6a/attempt_fresh123"
            target = project_root / remote_root
            self.assertFalse((project_root / "runs" / "NTL-R06A" / "W2").exists())

            def fake_run(args, **kwargs):
                if args[1:4] == ["volume", "ls", "--json"]:
                    return SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps([{"filename": f"{remote_root}/fold_report.json", "type": "file"}]),
                        stderr="",
                    )
                if args[1:3] == ["volume", "get"]:
                    Path(args[-1]).write_bytes(b"sealed report")
                    return SimpleNamespace(returncode=0, stdout="", stderr="")
                self.fail(f"unexpected Modal CLI command: {args}")

            with patch.object(e6, "PROJECT_ROOT", project_root):
                result = e6._pull_sealed_volume_attempt(
                    remote_relative_path=remote_root, local_attempt_path=target,
                    modal_cli="modal-test", run=fake_run,
                )
            self.assertEqual(result, target.resolve())
            self.assertTrue((project_root / "runs" / "NTL-R06A" / "W2").is_dir())
            self.assertEqual((target / "fold_report.json").read_bytes(), b"sealed report")

    def test_volume_pullers_reject_w2_root_as_remote_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir).resolve()
            w2_root = project_root / "runs" / "NTL-R06A" / "W2"
            local_attempt = w2_root / ("a" * 64) / "e6a" / "attempt_12345678"
            local_attempt.mkdir(parents=True)
            with patch.object(e6, "PROJECT_ROOT", project_root):
                with self.assertRaises(e6.DataContractError):
                    e6._pull_sealed_volume_attempt(
                        remote_relative_path="runs/NTL-R06A/W2", local_attempt_path=local_attempt,
                        modal_cli="modal-test", run=lambda *args, **kwargs: self.fail("Modal CLI must not run"),
                    )
                with self.assertRaises(e6.DataContractError):
                    e6._pull_aggregate_volume_outputs(
                        remote_relative_path="runs/NTL-R06A/W2", local_attempt_path=local_attempt,
                        modal_cli="modal-test", run=lambda *args, **kwargs: self.fail("Modal CLI must not run"),
                    )

    def test_sealed_volume_attempt_pull_rejects_nonempty_destinations_and_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir).resolve()
            with patch.object(e6, "PROJECT_ROOT", project_root):
                (project_root / "runs" / "NTL-R06A" / "W2").mkdir(parents=True)
                remote_root = f"runs/NTL-R06A/W2/{'b' * 64}/e6a/attempt_12345678"
                target = project_root / remote_root
                target.mkdir(parents=True)
                (target / "keep.bin").write_bytes(b"immutable")
                calls: list[list[str]] = []
                with self.assertRaisesRegex(e6.DataContractError, "already exists and is non-empty"):
                    e6._pull_sealed_volume_attempt(
                        remote_relative_path=remote_root, local_attempt_path=target,
                        modal_cli="modal-test", run=lambda args, **kwargs: calls.append(args),
                    )
                self.assertEqual(calls, [])

                traversal_root = f"runs/NTL-R06A/W2/{'c' * 64}/e6a/attempt_abcdefgh"
                traversal_target = project_root / traversal_root
                traversal_target.mkdir(parents=True)

                def malicious_listing(args, **kwargs):
                    return SimpleNamespace(
                        returncode=0,
                        stdout=json.dumps([{"filename": f"{traversal_root}/outer_0/../escape.bin", "type": "file"}]),
                        stderr="",
                    )

                with self.assertRaises(e6.DataContractError):
                    e6._pull_sealed_volume_attempt(
                        remote_relative_path=traversal_root, local_attempt_path=traversal_target,
                        modal_cli="modal-test", run=malicious_listing,
                    )
                with self.assertRaises(e6.DataContractError):
                    e6._pull_sealed_volume_attempt(
                        remote_relative_path=f"runs/NTL-R06A/W2/../escape/{'c' * 8}",
                        local_attempt_path=traversal_target, modal_cli="modal-test", run=malicious_listing,
                    )

    def test_sealed_volume_attempt_pull_rejects_symlinked_ancestors_and_w2_root(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir).resolve()
            w2_root = project_root / "runs" / "NTL-R06A" / "W2"
            w2_root.mkdir(parents=True)
            real_parent = w2_root / "real_parent"
            real_parent.mkdir()
            symlinked_parent = w2_root / "symlinked_parent"
            symlinked_parent.symlink_to(real_parent, target_is_directory=True)
            with patch.object(e6, "PROJECT_ROOT", project_root):
                with self.assertRaisesRegex(e6.DataContractError, "contains a symlinked component"):
                    e6._pull_sealed_volume_attempt(
                        remote_relative_path=f"runs/NTL-R06A/W2/{'d' * 64}/e6a/attempt_abcdefgh",
                        local_attempt_path=symlinked_parent / "attempt_abcdefgh",
                        modal_cli="modal-test", run=lambda *args, **kwargs: self.fail("Modal CLI must not run"),
                    )
                with self.assertRaisesRegex(e6.DataContractError, "must be a strict descendant"):
                    e6._pull_sealed_volume_attempt(
                        remote_relative_path=f"runs/NTL-R06A/W2/{'d' * 64}/e6a/attempt_abcdefgh",
                        local_attempt_path=w2_root,
                        modal_cli="modal-test", run=lambda *args, **kwargs: self.fail("Modal CLI must not run"),
                    )

    def test_finalize_existing_attempt_recovers_and_aggregates_without_gpu_calls(self) -> None:
        events: list[str] = []
        attempt_id = "825cd5ecec074f3e8a6bc4a4b5586dfe"
        digest = "588950cb5143dda1ac1c3b6bf666031bf7715a911898f5db2804b05bde591846"
        revision = "d" * 40
        finalized_args: list[tuple[object, ...]] = []

        class Remote:
            def __init__(self, name, callback):
                self.name = name
                self.callback = callback
                self.calls = 0

            def remote(self, *args, **kwargs):
                self.calls += 1
                events.append(self.name)
                return self.callback(*args, **kwargs)

            def get_current_stats(self):
                return SimpleNamespace(num_total_runners=0, num_running_inputs=0)

        def forbidden(name):
            return Remote(name, lambda *args, **kwargs: self.fail(f"{name} must not run in finalize-only mode"))

        def finalize(variant, current_attempt, current_digest, config, preflight_timing, fold_seconds):
            finalized_args.append((variant, current_attempt, current_digest, config, preflight_timing, fold_seconds))
            self.assertEqual(variant, "e6a")
            self.assertEqual(current_attempt, attempt_id)
            self.assertEqual(current_digest, digest)
            self.assertEqual(config["resolved_commit_sha"], revision)
            self.assertEqual(config["max_content_tokens"], 512)
            self.assertTrue(preflight_timing["recovered_existing_attempt"])
            self.assertEqual(set(fold_seconds), {"0", "1", "2", "3", "4"})
            self.assertTrue(all(value == 10.0 for value in fold_seconds.values()))
            return {"status": "ALL_FIVE_FOLDS_SEALED", "invocation_wall_seconds": 0.01}

        remote_functions = {
            "verify": forbidden("verify"), "cache": forbidden("cache"), "audit": forbidden("audit"),
            "preflight": forbidden("preflight"), "chunk": forbidden("chunk"),
            "finalize": Remote("finalize", finalize),
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            project_root = Path(temp_dir)
            ledger_path = project_root / "modal_cost_ledger.json"

            def puller(*, remote_relative_path, local_attempt_path):
                events.append("pull")
                self.assertEqual(remote_relative_path, f"runs/NTL-R06A/W2/{digest}/e6a/attempt_{attempt_id}")
                local_attempt_path.mkdir(parents=True, exist_ok=True)
                for fold in range(5):
                    fold_dir = local_attempt_path / f"outer_{fold}"
                    fold_dir.mkdir()
                    report = {
                        "format": "ntl_r06a_wave2_e6_fold_report_v1",
                        "experiment_id": e6.MODEL_SPECS["e6a"]["experiment_id"],
                        "variant": "e6a", "fold": fold, "config_digest": digest,
                        "model_revision": revision, "tokenizer_max_content_tokens": 512,
                        "config": {"variant": "e6a", "resolved_commit_sha": revision, "max_content_tokens": 512},
                        "token_prepare_seconds": 1.0,
                        "stage1": {"seconds": 2.0}, "stage2": {"seconds": 3.0},
                        "serialization_reload_seconds": 4.0,
                    }
                    (fold_dir / "fold_report.json").write_text(json.dumps(report), encoding="utf-8")
                return local_attempt_path

            def pull_aggregate(*, remote_relative_path, local_attempt_path):
                events.append("pull_aggregate")
                payloads = {
                    "oof.parquet": b"oof", "stage1_oof.parquet": b"stage1",
                    "metrics.json": b"metrics", "timing.json": b"timing",
                }
                records = {}
                for name, payload in payloads.items():
                    (local_attempt_path / name).write_bytes(payload)
                    records[name] = {"size_bytes": len(payload), "sha256": e6._sha256_bytes(payload)}
                (local_attempt_path / "oof_manifest.json").write_text(json.dumps({"files": records}), encoding="utf-8")
                return [local_attempt_path / name for name in payloads]

            def verify_aggregates(path, **kwargs):
                events.append("verify_aggregates")
                manifest = json.loads((path / "oof_manifest.json").read_text(encoding="utf-8"))
                for name, record in manifest["files"].items():
                    payload = (path / name).read_bytes()
                    self.assertEqual(len(payload), record["size_bytes"])
                    self.assertEqual(e6._sha256_bytes(payload), record["sha256"])
                return {"status": "LOCAL_ARTIFACTS_VERIFIED_AND_RESCORED"}

            original_recheck = e6._recheck_dispatch_financial_headroom
            planned_gpu_values: list[float | None] = []

            def tracked_recheck(**kwargs):
                planned_gpu_values.append(kwargs.get("planned_gpu_seconds"))
                return original_recheck(**kwargs)

            with patch.object(e6, "PROJECT_ROOT", project_root), \
                    patch.object(e6, "verify_immutable_fold", side_effect=lambda path, **kwargs: {
                        "fold_report.json": Path(path, "fold_report.json").read_bytes(),
                    }) as fold_verifier, \
                    patch.object(e6, "_recheck_dispatch_financial_headroom", side_effect=tracked_recheck):
                result = e6._orchestrate_e6_campaign(
                    variant="e6a", credit_balance_usd=100, cumulative_real_spend_usd=0,
                    balance_observed_at_utc=datetime.now(timezone.utc).isoformat(),
                    finalize_existing_attempt=attempt_id, config_digest=digest,
                    remote_functions=remote_functions, cost_ledger_path=ledger_path,
                    artifact_puller=puller, aggregate_artifact_puller=pull_aggregate,
                    local_artifact_verifier=verify_aggregates,
                    container_drain_checker=lambda: events.append("drain") or {"status": "NO_ACTIVE_E6_CONTAINER"},
                )

            self.assertEqual(result["status"], "COMPLETED_ALL_FIVE_FOLDS")
            self.assertEqual(result["gpu_wall_seconds"], 0.0)
            self.assertGreater(result["cpu_wall_seconds"], 0.0)
            self.assertEqual(result["completed_fold_seconds"], {str(fold): 10.0 for fold in range(5)})
            self.assertTrue(all(
                record["timing_basis"] == "sealed_phase_lower_bound"
                for record in finalized_args[0][4]["fold_timings"].values()
            ))
            self.assertEqual(planned_gpu_values, [0.0])
            self.assertEqual(fold_verifier.call_count, 5)
            self.assertEqual(remote_functions["finalize"].calls, 1)
            self.assertEqual([remote_functions[key].calls for key in ("verify", "cache", "audit", "preflight", "chunk")], [0] * 5)
            self.assertLess(events.index("pull"), events.index("finalize"))
            self.assertLess(events.index("finalize"), events.index("pull_aggregate"))
            self.assertLess(events.index("pull_aggregate"), events.index("verify_aggregates"))
            self.assertLess(events.index("verify_aggregates"), events.index("drain"))
            self.assertEqual(len(finalized_args), 1)
            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(len(ledger["jobs"]), 1)
            self.assertEqual(ledger["jobs"][0]["status"], "COMPLETED_ALL_FIVE_FOLDS")
            self.assertEqual(ledger["jobs"][0]["gpu_wall_seconds"], 0.0)

    def test_finalize_existing_attempt_rejects_mismatched_and_invalid_arguments(self) -> None:
        invalid_pairs = (
            ("attempt123", ""), ("", "a" * 64), ("", ""), ("", "abcd1234"), ("short", "a" * 64),
            ("attempt/123", "a" * 64), ("attempt..123", "a" * 64),
            ("attempt123", "a" * 7), ("attempt123", "a" * 63 + "."),
            ("attempt123", "a" * 129),
        )
        for attempt_id, digest in invalid_pairs:
            with self.subTest(attempt_id=attempt_id, digest=digest):
                with self.assertRaises(e6.DataContractError):
                    e6._orchestrate_e6_campaign(
                        variant="e6a", credit_balance_usd=100, cumulative_real_spend_usd=0,
                        balance_observed_at_utc="not-read", remote_functions={},
                        finalize_existing_attempt=attempt_id, config_digest=digest,
                        cost_ledger_appender=lambda **kwargs: None,
                        container_drain_checker=lambda: {"status": "NO_ACTIVE_E6_CONTAINER"},
                    )

        calls: list[str] = []

        class MustNotDispatch:
            def __init__(self, name):
                self.name = name

            def remote(self, *args, **kwargs):
                calls.append(self.name)
                return {"invocation_wall_seconds": 0.0}

            def get_current_stats(self):
                return SimpleNamespace(num_total_runners=0, num_running_inputs=0)

        dispatch_handles = {
            name: MustNotDispatch(name)
            for name in ("verify", "cache", "audit", "preflight", "chunk", "finalize")
        }
        with self.assertRaises(e6.DataContractError):
            e6._orchestrate_e6_campaign(
                variant="e6a", credit_balance_usd=100, cumulative_real_spend_usd=0,
                balance_observed_at_utc=datetime.now(timezone.utc).isoformat(),
                remote_functions=dispatch_handles,
                finalize_existing_attempt="", config_digest="abcd1234",
                cost_ledger_appender=lambda **kwargs: None,
                container_drain_checker=lambda: {"status": "NO_ACTIVE_E6_CONTAINER"},
            )
        self.assertEqual(calls, [])

        with self.assertRaisesRegex(e6.DataContractError, "choose exactly one variant"):
            e6._orchestrate_e6_campaign(
                variant="e6c", credit_balance_usd=100, cumulative_real_spend_usd=0,
                balance_observed_at_utc="not-read", remote_functions={"finalize": object()},
                finalize_existing_attempt="attempt123", config_digest="a" * 64,
                cost_ledger_appender=lambda **kwargs: None,
                container_drain_checker=lambda: {"status": "NO_ACTIVE_E6_CONTAINER"},
            )

    def test_sealed_fold_timing_requires_direct_durations_to_cover_phase_sum(self) -> None:
        attempt_root = Path("/synthetic/sealed-e6-attempt")
        digest = "e" * 64
        revision = "f" * 40

        def reports_with(direct_field=None, direct_seconds=None):
            reports = []
            for fold in range(5):
                report = {
                    "experiment_id": e6.MODEL_SPECS["e6a"]["experiment_id"],
                    "variant": "e6a", "fold": fold, "config_digest": digest,
                    "model_revision": revision, "tokenizer_max_content_tokens": 512,
                    "config": {
                        "experiment_id": e6.MODEL_SPECS["e6a"]["experiment_id"],
                        "variant": "e6a", "resolved_commit_sha": revision, "max_content_tokens": 512,
                    },
                    "token_prepare_seconds": 1.0,
                    "stage1": {"seconds": 2.0}, "stage2": {"seconds": 3.0},
                    "serialization_reload_seconds": 4.0,
                }
                if direct_field is not None:
                    report[direct_field] = direct_seconds
                reports.append(report)
            return reports

        def run_reconstruction(reports):
            def fake_verify(fold_dir, *, fold, **kwargs):
                return {"fold_report.json": json.dumps(reports[fold]).encode("utf-8")}

            with patch.object(e6, "verify_immutable_fold", side_effect=fake_verify):
                return e6._reconstruct_sealed_attempt_metadata(
                    attempt_root=attempt_root, variant="e6a", attempt_id="attempt123", config_digest=digest,
                )

        for direct_seconds in (9.0, 10.0 - 1e-12, 9.999999999999998):
            with self.subTest(direct_seconds=direct_seconds):
                with self.assertRaisesRegex(e6.DataContractError, "shorter than its recorded phase durations"):
                    run_reconstruction(reports_with("fold_inclusive_seconds", direct_seconds))

        _, completed, preflight_timing = run_reconstruction(reports_with("fold_pre_commit_seconds", 10.25))
        self.assertEqual(completed, {str(fold): 10.25 for fold in range(5)})
        self.assertTrue(all(
            record["timing_basis"] == "fold_pre_commit_seconds"
            for record in preflight_timing["fold_timings"].values()
        ))

        _, legacy_completed, legacy_timing = run_reconstruction(reports_with())
        self.assertEqual(legacy_completed, {str(fold): 10.0 for fold in range(5)})
        self.assertTrue(all(
            record["timing_basis"] == "sealed_phase_lower_bound"
            for record in legacy_timing["fold_timings"].values()
        ))

    def test_oof_schema_arrow_scope_and_metrics_bare_label_adapter(self) -> None:
        import pandas as pd
        import pyarrow.parquet as pq

        truth = pd.DataFrame({
            "id": [f"synthetic-{index:02d}" for index in range(18)],
            "prompt_id": [f"prompt-{index:02d}" for index in range(18)],
            "r06_dev_fold": [index % 5 for index in range(18)],
            "model": list(CANONICAL_LABELS),
        })
        probabilities = np.full((18, 18), 1e-6, dtype=np.float64)
        probabilities[np.arange(18), np.arange(18)] = 1.0
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        frame = e6._make_oof_frame(truth, probabilities, experiment_id="synthetic-e6")
        payload = e6._serialize_oof_parquet(frame, experiment_id="synthetic-e6")
        e6._validate_oof_parquet_metadata(payload, experiment_id="synthetic-e6")
        roundtrip = pq.read_table(__import__("io").BytesIO(payload)).to_pandas()
        self.assertEqual(list(roundtrip.columns), list(frame.columns))
        metric = e6.metrics_adapter(truth, frame)
        self.assertAlmostEqual(metric["balanced_accuracy_18"], 1.0, places=12)
        views = e6._probability_metric_views(truth, probabilities)
        self.assertAlmostEqual(
            views["evaluate_predictions"]["multi_class_log_loss"],
            views["clip_1e-12"]["multi_class_log_loss"],
            places=12,
        )


if __name__ == "__main__":
    unittest.main()
