from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from whatsllm.experiments.r11 import contracts
from whatsllm.experiments.r11.contracts import (
    ALLOWED_PHYSICAL_GPUS,
    EDGE_WEIGHTS,
    GROUP_INDICES,
    LABEL_TO_INDEX,
    PAIR_EDGES,
    R11ContractError,
    assert_no_leakage,
    build_d2_fit_frame,
    build_double_excluded_split,
    build_outer_split,
    d2_class_weights,
    validate_artifact_path,
    validate_data_frames,
    verify_backbone_bundle,
    verify_registry_lock,
    verify_oof_rows,
    validate_single_passage_inputs,
    write_json,
    write_numeric_npz,
    read_numeric_npz,
)
from whatsllm.schema import CANONICAL_LABELS


def _fixture_frames():
    dev_rows = []
    for fold in range(5):
        for prompt_ix in range(10):
            prompt = f"D{fold}-{prompt_ix:02d}"
            for label in CANONICAL_LABELS:
                dev_rows.append({"id": f"dev-{len(dev_rows)}", "prompt_id": prompt,
                                 "label": label, "fold": fold, "source_group": "official"})
    p1_rows = []
    for prompt_ix in range(137):
        for label in CANONICAL_LABELS:
            p1_rows.append({"id": f"p1-{len(p1_rows)}", "prompt_id": f"P1-{prompt_ix:03d}",
                            "label": label, "fold": -1, "source_group": "p1"})
    p2_rows = []
    for prompt_ix in range(69):
        count = 11 if prompt_ix < 61 else 12
        for label_ix in range(count):
            p2_rows.append({"id": f"p2-{len(p2_rows)}", "prompt_id": f"P2-{prompt_ix:03d}",
                            "label": CANONICAL_LABELS[label_ix], "fold": -1, "source_group": "p2"})
    return pd.DataFrame(dev_rows), pd.DataFrame(p1_rows), pd.DataFrame(p2_rows)


class R11ContractsTests(unittest.TestCase):
    def test_frozen_label_groups_edges_and_mass(self):
        self.assertEqual(len(CANONICAL_LABELS), 18)
        self.assertEqual(tuple(LABEL_TO_INDEX), tuple(CANONICAL_LABELS))
        self.assertEqual(tuple(len(GROUP_INDICES[name]) for name in ("G0", "G1", "G2")), (7, 4, 7))
        self.assertEqual(len(PAIR_EDGES), 48)
        self.assertAlmostEqual(float(np.sum(EDGE_WEIGHTS)), 1.0, places=14)
        for label_ix in range(18):
            incident = sum(weight for edge, weight in zip(PAIR_EDGES, EDGE_WEIGHTS) if label_ix in edge)
            self.assertAlmostEqual(incident, 1.0 / 9.0, places=14)

    def test_signed_registry_lock_and_single_passage_input_contract(self):
        registry = verify_registry_lock(Path.cwd())
        self.assertEqual(registry["execution_status"], "GO")
        self.assertEqual(registry["r06_split_sha256"], contracts.SPLIT_SHA256)
        self.assertEqual(registry["backbone_weight_sha256"], "dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5")
        validate_single_passage_inputs("one passage")
        validate_single_passage_inputs({"text": "one passage"})
        with self.assertRaises(R11ContractError):
            validate_single_passage_inputs({"text": "x", "prompt_id": "not-inference-input"})
        with self.assertRaises(R11ContractError):
            validate_single_passage_inputs(["one passage"])

    def test_outer_and_double_excluded_splits_have_no_leakage(self):
        folds = np.repeat(np.arange(5, dtype=np.int64), 180)
        outer = build_outer_split(folds, 2)
        self.assertEqual((len(outer.train_indices), len(outer.heldout_indices)), (720, 180))
        double = build_double_excluded_split(folds, (1, 4))
        self.assertEqual((len(double.train_indices), len(double.heldout_indices)), (540, 360))
        self.assertFalse(set(outer.train_indices) & set(outer.heldout_indices))
        with self.assertRaises(R11ContractError):
            build_double_excluded_split(folds, (1, 1))
        with self.assertRaises(R11ContractError):
            assert_no_leakage(["a"], ["b"], ["prompt-a"], ["prompt-a"])

    def test_dev_p1_p2_contract_and_d2_row_counts(self):
        dev, p1, p2 = _fixture_frames()
        validate_data_frames(dev, p1, p2)
        outer = build_d2_fit_frame(dev, p1, p2, (0,))
        double = build_d2_fit_frame(dev, p1, p2, (0, 1))
        self.assertEqual(len(outer), 3953)
        self.assertEqual(len(double), 3773)
        self.assertEqual(int(outer.source_group.eq("official").sum()), 720)
        self.assertEqual(int(double.source_group.eq("official").sum()), 540)
        self.assertFalse(outer.loc[outer.source_group.eq("official"), "fold"].eq(0).any())
        self.assertFalse(double.loc[double.source_group.eq("official"), "fold"].isin((0, 1)).any())
        weights = d2_class_weights(outer.label.tolist(), outer.source_group.tolist())
        self.assertEqual(weights.shape, (3953,))
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=12)
        with self.assertRaises(R11ContractError):
            build_d2_fit_frame(dev, p1, p2, (0, 1, 2))

    def test_oof_keys_and_output_path_contract(self):
        dev, _, _ = _fixture_frames()
        verify_oof_rows(dev.rename(columns={"source_group": "source"}))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.assertEqual(validate_artifact_path(root, "runs/NTL-R11/test.json").resolve(), (root / "runs/NTL-R11/test.json").resolve())
            with self.assertRaises(R11ContractError):
                validate_artifact_path(root, "runs/NTL-R10/new.json")
            with self.assertRaises(R11ContractError):
                validate_artifact_path(root, "../outside.json")

    def test_backbone_digest_verifier_uses_only_pinned_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(json.dumps({"model_type": "deberta-v2", "hidden_size": 1024,
                                                            "num_hidden_layers": 24}), encoding="utf-8")
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            (root / "tokenizer_config.json").write_text(json.dumps({"truncation_side": "right"}), encoding="utf-8")
            save_file({"tensor": torch.ones(1)}, str(root / "model.safetensors"))
            registry = {"backbone_verification": {
                "config_sha256": contracts.sha256_file(root / "config.json"),
                "tokenizer_sha256": contracts.sha256_file(root / "tokenizer.json"),
                "tokenizer_config_sha256": contracts.sha256_file(root / "tokenizer_config.json")},
                "backbone_weight_sha256": contracts.sha256_file(root / "model.safetensors")}
            observed = verify_backbone_bundle(root, registry)
            self.assertEqual(set(observed), {"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"})

    def test_safe_json_and_numeric_npz_are_create_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            json_path = root / "manifest.json"
            digest = write_json(json_path, {"status": "COMPLETE", "rows": 2})
            self.assertEqual(len(digest), 64)
            with self.assertRaises(FileExistsError):
                write_json(json_path, {"status": "SECOND"})
            with self.assertRaises(R11ContractError):
                write_json(root / "bad.json", {"password": "hidden"})
            npz = root / "values.npz"
            write_numeric_npz(npz, scores=np.asarray([1.0, 2.0]), labels=np.asarray(["a", "b"]))
            loaded = read_numeric_npz(npz)
            np.testing.assert_array_equal(loaded["scores"], [1.0, 2.0])
            with self.assertRaises(R11ContractError):
                write_numeric_npz(root / "unsafe.npz", objects=np.asarray([object()], dtype=object))

    def test_gpu_allowlist_and_safe_io_ast(self):
        self.assertEqual(ALLOWED_PHYSICAL_GPUS, frozenset((0, 1, 2, 5)))
        package = Path(__file__).resolve().parents[1] / "src" / "whatsllm" / "experiments" / "r11"
        forbidden_modules = {"pickle", "joblib"}
        for source in package.glob("*.py"):
            if source.name.startswith("._"):
                continue
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name.split(".")[0] in forbidden_modules for alias in node.names), source.name)
                elif isinstance(node, ast.ImportFrom):
                    self.assertNotIn((node.module or "").split(".")[0], forbidden_modules, source.name)
                elif isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                        module_name = node.func.value.id
                        if module_name in forbidden_modules:
                            self.fail(f"unsafe deserializer call in {source.name}")


if __name__ == "__main__":
    unittest.main()
