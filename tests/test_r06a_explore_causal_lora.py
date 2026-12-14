"""Fast deterministic CPU checks for the R06A E2a LoRA contract."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src"
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r06a.modal_r06a_explore_causal_lora import (
    APP_NAME,
    E2A_MODEL,
    E2_MODEL_MANIFEST_PATH,
    GPU_FUNCTION_OPTIONS,
    LoRALinear,
    MODAL_FUNCTION_OPTIONS,
    RELEASE_CONFIG,
    _assert_lora_head_only_trainable,
    _entry_from_local_model_cache,
    _trainable_parameter_names,
    _verified_entry_from_manifest,
    compute_d2_class_mass_weights,
    prepare_lora_classifier,
)


class _TinyAttention(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(width, width)
        self.k_proj = nn.Linear(width, width)
        self.v_proj = nn.Linear(width, width)
        self.o_proj = nn.Linear(width, width)


class _TinyBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.self_attn = _TinyAttention(width)
        self.mlp = nn.Linear(width, width)


class _TinyCausalModel(nn.Module):
    def __init__(self, width: int = 5, blocks: int = 2) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([_TinyBlock(width) for _ in range(blocks)])
        self.extra_projection = nn.Linear(width, width)


class LoRALinearTests(unittest.TestCase):
    def test_zero_initialized_lora_is_identical_to_its_base_linear(self) -> None:
        torch.manual_seed(19)
        base = nn.Linear(7, 4)
        wrapped = LoRALinear(base, r=3, lora_alpha=6, lora_dropout=0.05)
        inputs = torch.randn(6, 7)
        expected = base(inputs)
        actual = wrapped(inputs)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(wrapped.lora_B, torch.zeros_like(wrapped.lora_B)))

    def test_all_and_only_lora_and_classifier_head_parameters_are_trainable(self) -> None:
        torch.manual_seed(23)
        model = _TinyCausalModel()
        head, wrapped = prepare_lora_classifier(model, hidden_size=5, num_labels=len(CANONICAL_LABELS))
        _assert_lora_head_only_trainable(model, head)
        trainable = _trainable_parameter_names(model, head)
        expected = {
            f"base.model.layers.{block}.self_attn.{projection}.lora_{matrix}"
            for block in range(2)
            for projection in ("q_proj", "k_proj", "v_proj", "o_proj")
            for matrix in ("A", "B")
        }
        expected.update({"head.weight", "head.bias"})
        self.assertEqual(trainable, expected)
        self.assertEqual(len(wrapped), 8)
        self.assertTrue(all(not parameter.requires_grad for name, parameter in model.named_parameters() if ".base_linear." in name))

    def test_d2_weights_have_mean_one_and_exact_per_class_two_to_one_mass(self) -> None:
        official = [label for label in CANONICAL_LABELS for _ in range(4)]
        external = [label for label in CANONICAL_LABELS for _ in range(6)]
        weights = compute_d2_class_mass_weights(official, external)
        self.assertAlmostEqual(float(weights.mean()), 1.0, places=12)
        for index, _label in enumerate(CANONICAL_LABELS):
            official_mass = float(weights[index * 4 : (index + 1) * 4].sum())
            external_mass = float(weights[len(official) + index * 6 : len(official) + (index + 1) * 6].sum())
            self.assertAlmostEqual(official_mass / external_mass, 2.0, places=12)

    def test_modal_resources_use_one_shot_l40s_and_cpu_cache_contract(self) -> None:
        self.assertEqual(APP_NAME, "whatsllm-r06a-explore-e2-l40s")
        self.assertEqual(RELEASE_CONFIG, {
            "single_use_containers": True,
            "min_containers": 0,
            "scaledown_window": 2,
            "max_containers": 1,
        })
        self.assertEqual(GPU_FUNCTION_OPTIONS["gpu"], "L40S")
        self.assertEqual(GPU_FUNCTION_OPTIONS["timeout"], 2700)
        self.assertEqual(GPU_FUNCTION_OPTIONS["memory"], 32768)
        self.assertTrue(all(options["single_use_containers"] for options in MODAL_FUNCTION_OPTIONS.values()))
        self.assertEqual(E2A_MODEL["effective_batch"], E2A_MODEL["microbatch"] * E2A_MODEL["grad_accum"])

    def test_e2_manifest_is_isolated_and_existing_local_model_cache_is_reusable(self) -> None:
        self.assertEqual(E2_MODEL_MANIFEST_PATH, "/vol/models/r06a_e2_download_manifest.json")
        revision = "a" * 40
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary) / "qwen3-1.7b-base"
            metadata_dir = model_dir / ".cache/huggingface/download"
            metadata_dir.mkdir(parents=True)
            (model_dir / "model.safetensors").write_bytes(b"cached weights")
            (metadata_dir / "model.safetensors.metadata").write_text(
                f"etag\n{revision}\n0\n", encoding="utf-8"
            )
            entry = _entry_from_local_model_cache("Qwen/Qwen3-1.7B-Base", model_dir)
        self.assertIsNotNone(entry)
        self.assertEqual(entry["resolved_commit_sha"], revision)
        self.assertTrue(entry["files_manifest_sha256"])
        self.assertTrue(entry["safetensors_manifest_sha256"])

    def test_e2_reuses_qwen17_from_temporary_r06a_lm_manifest(self) -> None:
        revision = "ea980cb0a6c2ae4b936e82123acc929f1cec04c1"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_dir = root / "qwen3-1.7b-base"
            model_dir.mkdir()
            payload = b"cached qwen3-1.7b safetensors inventory fixture"
            (model_dir / "model.safetensors").write_bytes(payload)
            lm_manifest = root / "r06a_lm_download_manifest.json"
            lm_manifest.write_text(json.dumps({
                "models": {
                    "qwen3": {
                        "repo_id": "Qwen/Qwen3-1.7B-Base",
                        "resolved_commit_sha": revision,
                        "files": [{
                            "path": "model.safetensors",
                            "size_bytes": len(payload),
                            "sha256": hashlib.sha256(payload).hexdigest(),
                        }],
                    }
                }
            }), encoding="utf-8")
            verified = _verified_entry_from_manifest(
                lm_manifest,
                "qwen3",
                "Qwen/Qwen3-1.7B-Base",
                model_dir,
            )
            self.assertIsNotNone(verified)
            self.assertEqual(verified["resolved_commit_sha"], revision)
            self.assertEqual(verified["files"][0]["size_bytes"], len(payload))

            corrupt = json.loads(lm_manifest.read_text(encoding="utf-8"))
            corrupt["models"]["qwen3"]["files"][0]["sha256"] = "0" * 64
            lm_manifest.write_text(json.dumps(corrupt), encoding="utf-8")
            self.assertIsNone(_verified_entry_from_manifest(
                lm_manifest,
                "qwen3",
                "Qwen/Qwen3-1.7B-Base",
                model_dir,
            ))


if __name__ == "__main__":
    unittest.main()
