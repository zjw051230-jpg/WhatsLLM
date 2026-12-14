"""Offline synthetic contract tests for R06A Wave-2 E7."""
from __future__ import annotations

import json
from datetime import datetime, timezone
import hashlib
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from whatsllm.schema import CANONICAL_LABELS
import whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement as e7_module
from whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement import (
    DataContractError,
    APP_INCLUDE_SOURCE,
    APP_NAME,
    IMAGE_ENV,
    INFLIGHT_DEADLINE_MARGIN_SECONDS,
    INVOCATION_SHUTDOWN_RESERVE_SECONDS,
    MAX_UPLOAD_BYTES,
    MAX_VARIANT_GPU_SECONDS,
    OBSERVED_FORMULA_TO_REAL_MULTIPLIER,
    STAGE1_UPDATES,
    SUBMISSION_SCOPE,
    TRAINING_SCOPE,
    TimingGateStop,
    UploadBudgetError,
    _parquet_bytes,
    _assert_dev_split_join,
    _assert_strict_file_path,
    _accumulated_update,
    _cache_e7_models_remote,
    _canonical_json_bytes,
    _create_modal_app,
    _credit_observation_from_environment,
    _copy_immutable_checkpoint,
    _ensure_safetensors_weights,
    _gpu_seconds_recorded,
    _invoke_gpu_remote,
    _model_file_entries,
    _outer_fold_remote,
    _pending_e7_gpu_seconds,
    _persist_downloaded_e7_artifacts,
    _resolve_project_root,
    _scope_metadata,
    _sha256_bytes,
    _sha256_file,
    _stratified_epoch_permutation,
    _train_stage1,
    _train_stage2,
    _capture_native_classifier_input,
    account_upload_bytes,
    account_image_upload_bytes,
    capture_l2sp_anchor,
    compute_d2_weights,
    evaluation_probability_frame,
    layerwise_learning_rates,
    l2sp_penalty,
    multisample_dropout_logits,
    normalize_checkpoint_state,
    rdrop_multisample_row_loss,
    tensor_state_sha256,
    validate_checkpoint_dtypes,
    validate_oof_contract,
    validate_stage_fit_scope,
    _variant_budget_allows_fold,
    _verify_model_manifest,
    _verify_modal_drained,
    _run_modal_job,
    _write_final_comparison_report,
    _write_fold_artifacts,
    VARIANTS,
)


class TinyOutput:
    def __init__(self, logits: torch.Tensor):
        self.logits = logits


class InstrumentedTinyEncoder(nn.Module):
    """A tiny encoder exposing a directly connected final native dropout."""

    def __init__(self):
        super().__init__()
        self.embeddings = nn.Embedding(32, 16)
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([nn.Linear(16, 16), nn.Linear(16, 16)])
        self.final_dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(16, len(CANONICAL_LABELS))

    def forward(self, input_ids: torch.Tensor):
        hidden = self.embeddings(input_ids)
        for layer in self.encoder.layer:
            hidden = torch.tanh(layer(hidden))
        pooled = hidden[:, 0, :]
        logits = self.classifier(self.final_dropout(pooled))
        return TinyOutput(logits)


class E7OfflineContractTests(unittest.TestCase):
    def test_stage1_preflight_excludes_warmup_from_steady_state_projection(self):
        import pandas as pd

        official = pd.DataFrame({
            "id": [f"official-{index}" for index in range(720)],
            "model": [CANONICAL_LABELS[index % len(CANONICAL_LABELS)] for index in range(720)],
            "text": ["official text"] * 720,
        })
        external = pd.DataFrame({
            "id": [f"external-{index}" for index in range(3233)],
            "model": [CANONICAL_LABELS[index % len(CANONICAL_LABELS)] for index in range(3233)],
            "text": ["external text"] * 3233,
        })

        def train_with_durations(durations):
            clock_values = [0.0]
            elapsed = 0.0
            for index, duration in enumerate(durations):
                clock_values.append(elapsed)  # update_started
                elapsed += float(duration)
                clock_values.append(elapsed)  # update duration
                if index == 11:
                    clock_values.append(elapsed)  # elapsed probe time
            clock_values.append(elapsed)  # final wall time
            clock = iter(clock_values)
            model = nn.Linear(1, 1)
            with patch.object(e7_module, "compute_d2_weights", return_value=np.ones(3953, dtype=np.float64)), patch.object(
                e7_module, "_token_length_bins", return_value=np.arange(3953, dtype=np.int8) % 4
            ), patch.object(
                e7_module, "build_llrd_parameter_groups", return_value=[{"params": list(model.parameters())}]
            ), patch.object(
                e7_module, "_accumulated_update", return_value=1.0
            ), patch.object(
                e7_module, "time", SimpleNamespace(perf_counter=lambda: next(clock))
            ):
                return _train_stage1(
                    model,
                    tokenizer=object(),
                    official=official,
                    external=external,
                    variant="E7a",
                    seed=2,
                    device=torch.device("cpu"),
                )

        warmup_and_steady = [6.0, 2.0, 2.0, 2.0] + [0.1] * 8 + [0.1] * (STAGE1_UPDATES - 12)
        result = train_with_durations(warmup_and_steady)
        self.assertEqual(result["updates"], STAGE1_UPDATES)
        self.assertAlmostEqual(result["preflight_sample_mean_update_seconds"], 0.1)
        self.assertEqual(len(result["preflight_length_bins"]), 12)
        self.assertEqual(result["preflight_length_bins"][:4], [0, 1, 2, 3])
        self.assertEqual(set(result["preflight_length_bins"][4:12]), {0, 1, 2, 3})

        slow_steady = [6.0, 2.0, 2.0, 2.0] + [2.0] * 8 + [0.1] * (STAGE1_UPDATES - 12)
        with self.assertRaises(TimingGateStop) as raised:
            train_with_durations(slow_steady)
        evidence = raised.exception.evidence
        self.assertEqual(evidence["stage1_sample_updates"], 12)
        self.assertEqual(evidence["warmup_updates"], 4)
        self.assertEqual(evidence["steady_sample_updates"], 8)
        self.assertEqual(evidence["warmup_seconds"], 12.0)
        self.assertEqual(evidence["steady_mean_update_seconds"], 2.0)
        self.assertGreater(evidence["projected_stage1_five_fold_seconds_with_reserve"], MAX_VARIANT_GPU_SECONDS)

    def test_stage1_and_stage2_abort_when_deadline_expires_during_an_update(self):
        import pandas as pd

        official = pd.DataFrame({
            "id": [f"official-{index}" for index in range(720)],
            "model": [CANONICAL_LABELS[index % len(CANONICAL_LABELS)] for index in range(720)],
            "text": ["official text"] * 720,
        })
        external = pd.DataFrame({
            "id": [f"external-{index}" for index in range(3233)],
            "model": [CANONICAL_LABELS[index % len(CANONICAL_LABELS)] for index in range(3233)],
            "text": ["external text"] * 3233,
        })

        for stage in ("stage1", "stage2"):
            with self.subTest(stage=stage):
                deadline = 0.1
                clock = {"now": 0.0}
                model = nn.Linear(1, 1)

                def expire_during_update(*_args, **kwargs):
                    self.assertEqual(kwargs["deadline_monotonic"], deadline)
                    clock["now"] = deadline + 0.01
                    return 1.0

                with patch.object(
                    e7_module,
                    "compute_d2_weights",
                    return_value=np.ones(3953, dtype=np.float64),
                ), patch.object(
                    e7_module,
                    "_token_length_bins",
                    return_value=np.arange(3953 if stage == "stage1" else 720, dtype=np.int8) % 4,
                ), patch.object(
                    e7_module,
                    "build_llrd_parameter_groups",
                    return_value=[{"params": list(model.parameters())}],
                ), patch.object(
                    e7_module,
                    "_accumulated_update",
                    side_effect=expire_during_update,
                ) as update, patch.object(
                    e7_module,
                    "time",
                    SimpleNamespace(perf_counter=lambda: clock["now"]),
                ):
                    with self.assertRaises(TimingGateStop) as raised:
                        if stage == "stage1":
                            _train_stage1(
                                model,
                                tokenizer=object(),
                                official=official,
                                external=external,
                                variant="E7a",
                                seed=2,
                                device=torch.device("cpu"),
                                deadline_monotonic=deadline,
                            )
                        else:
                            _train_stage2(
                                model,
                                tokenizer=object(),
                                official=official,
                                variant="E7a",
                                seed=3,
                                device=torch.device("cpu"),
                                anchor={name: value.detach().clone() for name, value in model.state_dict().items()},
                                stage1_wall_seconds=1.0,
                                deadline_monotonic=deadline,
                            )

                self.assertEqual(update.call_count, 1)
                self.assertEqual(raised.exception.evidence["stage"], stage)
                self.assertEqual(raised.exception.evidence["update_index"], 0)
                self.assertAlmostEqual(raised.exception.evidence["elapsed_past_deadline_seconds"], 0.01)

    def test_accumulated_update_checks_deadline_between_microbatch_input_and_forward(self):
        import pandas as pd

        clock = {"now": 0.0}
        model = nn.Linear(1, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = pd.DataFrame({
            "id": [f"row-{index}" for index in range(32)],
            "model": [CANONICAL_LABELS[index % len(CANONICAL_LABELS)] for index in range(32)],
            "text": ["sample"] * 32,
        })

        def expire_during_tokenization(*_args, **_kwargs):
            clock["now"] = 0.11
            return {"input_ids": torch.ones((16, 1), dtype=torch.long)}

        with patch.object(e7_module, "_set_optimizer_lr"), patch.object(
            e7_module, "_batch_inputs", side_effect=expire_during_tokenization
        ), patch.object(
            e7_module, "time", SimpleNamespace(perf_counter=lambda: clock["now"])
        ):
            with self.assertRaises(TimingGateStop) as raised:
                _accumulated_update(
                    model,
                    tokenizer=object(),
                    batch=batch,
                    weights=torch.ones(32),
                    variant="E7a",
                    stage="stage1",
                    optimizer=optimizer,
                    update_index=4,
                    total_updates=STAGE1_UPDATES,
                    warmup_steps=10,
                    device=torch.device("cpu"),
                    deadline_monotonic=0.1,
                )
        self.assertEqual(raised.exception.evidence["stage"], "stage1")
        self.assertEqual(raised.exception.evidence["update_index"], 4)

    def test_outer_fold_returns_timing_stop_before_variant_allowance_expires(self):
        import pandas as pd

        dev_rows = []
        for prompt_index in range(50):
            for row_index in range(18):
                absolute_index = prompt_index * 18 + row_index
                dev_rows.append({
                    "id": f"dev-{absolute_index}",
                    "prompt_id": f"prompt-{prompt_index}",
                    "r06_dev_fold": 0 if prompt_index < 10 else 1,
                    "model": CANONICAL_LABELS[absolute_index % len(CANONICAL_LABELS)],
                    "text": f"dev text {absolute_index}",
                })
        dev = pd.DataFrame(dev_rows)
        external = pd.DataFrame({
            "id": [f"external-{index}" for index in range(3233)],
            "model": [CANONICAL_LABELS[index % len(CANONICAL_LABELS)] for index in range(3233)],
            "text": [f"external text {index}" for index in range(3233)],
        })
        clock = {"now": 0.0}
        checked_model = {"resolved_commit_sha": "a" * 40}

        def expire_stage1(*_args, deadline_monotonic, **_kwargs):
            expected_deadline = 100.0 - min(INFLIGHT_DEADLINE_MARGIN_SECONDS, 25.0)
            self.assertEqual(deadline_monotonic, expected_deadline)
            clock["now"] = expected_deadline + 0.25
            raise TimingGateStop("synthetic deadline", {
                "stage": "stage1",
                "update_index": 11,
                "elapsed_past_deadline_seconds": 0.25,
            })

        with patch.object(
            e7_module,
            "_load_remote_inputs",
            return_value=(Path("/private/tmp"), dev, external, {"dev": "d" * 64}),
        ), patch.object(
            e7_module, "_load_cached_model_manifest", return_value=checked_model
        ), patch.object(
            e7_module, "_tokenizer_files_manifest", return_value=({}, "b" * 64)
        ), patch.object(
            e7_module, "_config_digest", return_value="c" * 64
        ), patch.object(
            e7_module, "_assert_no_cross_boundary_text"
        ), patch.object(
            e7_module, "validate_stage_fit_scope"
        ), patch.object(
            e7_module, "_torch_rng"
        ), patch.object(
            e7_module.torch.cuda, "is_available", return_value=True
        ), patch.object(
            e7_module.torch.cuda, "reset_peak_memory_stats"
        ), patch.object(
            e7_module, "_model_from_snapshot", return_value=(nn.Linear(1, 1), object())
        ), patch.object(
            e7_module, "_train_stage1", side_effect=expire_stage1
        ) as stage1, patch.object(
            e7_module, "_train_stage2"
        ) as stage2, patch.object(
            e7_module,
            "time",
            SimpleNamespace(perf_counter=lambda: clock["now"]),
        ):
            result = _outer_fold_remote(
                "E7a",
                0,
                "deadline_probe_123",
                "a" * 40,
                remaining_variant_gpu_seconds=100.0,
            )

        self.assertEqual(result["status"], "TIMING_STOP")
        self.assertEqual(result["timing_stop"]["stage"], "stage1")
        self.assertEqual(result["timing_stop"]["update_index"], 11)
        self.assertLessEqual(result["gpu_invocation_wall_seconds"], 100.0)
        self.assertEqual(stage1.call_count, 1)
        stage2.assert_not_called()

    def test_pytorch_bin_conversion_handles_tied_weights_and_is_idempotent(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            local_dir = Path(temporary)
            bin_path = local_dir / "pytorch_model.bin"
            standalone = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            shared = torch.arange(8, dtype=torch.float16).reshape(2, 4)
            torch.save({
                "standalone": standalone,
                "tied_a": shared,
                "tied_b": shared,
                "tied_view": shared[:, 1:],
            }, bin_path)

            from safetensors import safe_open

            real_replace = e7_module.os.replace

            def observe_atomic_replace(source, destination):
                staging_path = Path(source)
                self.assertTrue(staging_path.name.startswith(".model.safetensors.tmp."))
                with safe_open(str(staging_path), framework="pt", device="cpu") as handle:
                    self.assertEqual(set(handle.keys()), {"standalone", "tied_a", "tied_b", "tied_view"})
                return real_replace(source, destination)

            with patch.object(e7_module.os, "replace", side_effect=observe_atomic_replace) as atomic_replace, patch.object(
                e7_module.torch, "load", wraps=torch.load
            ) as torch_load:
                conversion = _ensure_safetensors_weights(local_dir)
            atomic_replace.assert_called_once()
            self.assertEqual(torch_load.call_args.kwargs["map_location"], "cpu")
            self.assertIs(torch_load.call_args.kwargs["weights_only"], True)
            self.assertTrue(conversion["converted_from_pytorch_bin"])
            self.assertEqual(conversion["source_pytorch_bin_sha256"], _sha256_file(bin_path))
            self.assertEqual(conversion["safetensors_file"], "model.safetensors")
            self.assertEqual(conversion["tensor_count"], 4)
            self.assertEqual(list(local_dir.glob(".model.safetensors.tmp.*")), [])

            from safetensors.torch import load_file

            converted = load_file(str(local_dir / "model.safetensors"), device="cpu")
            for key, expected in {
                "standalone": standalone,
                "tied_a": shared,
                "tied_b": shared,
                "tied_view": shared[:, 1:],
            }.items():
                self.assertTrue(torch.equal(converted[key], expected), key)

            files = _model_file_entries(local_dir)
            manifest = {
                "repo_id": "synthetic/tied-weights",
                "resolved_commit_sha": "a" * 40,
                "local_dir": local_dir.as_posix(),
                "files": files,
                "files_manifest_sha256": _sha256_bytes(_canonical_json_bytes(files)),
                "weights_conversion": conversion,
                **_scope_metadata(),
            }
            verified = _verify_model_manifest(manifest)
            self.assertTrue(verified["_verified"])
            self.assertIn("model.safetensors", {item["path"] for item in verified["files"]})

            with patch.object(e7_module.torch, "load", wraps=torch.load) as torch_load:
                already_converted = _ensure_safetensors_weights(local_dir)
            torch_load.assert_not_called()
            self.assertEqual(already_converted, {
                "converted_from_pytorch_bin": False,
                "validated_safetensors_files": ["model.safetensors"],
            })

    def test_corrupt_existing_safetensors_is_rejected_instead_of_accepted(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            local_dir = Path(temporary)
            (local_dir / "model.safetensors").write_bytes(b"truncated safetensors header")
            with self.assertRaises(DataContractError):
                _ensure_safetensors_weights(local_dir)

    def test_fold_artifacts_copy_fork_and_refined_checkpoint_bytes_immutably(self):
        from safetensors.torch import save_file as real_save_file

        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            fork_source = root / "fork_source.safetensors"
            refined_source = root / "refined_source.safetensors"
            fork_state = {
                "weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32),
                "counter": torch.tensor([4, 5], dtype=torch.int64),
            }
            refined_state = {
                "weight": torch.tensor([[1.5, 2.5], [3.5, 4.5]], dtype=torch.float32),
                "counter": torch.tensor([4, 5], dtype=torch.int64),
            }
            fork_metadata = {"variant": "E7a", "arm": "A_fork"}
            refined_metadata = {"variant": "E7a", "arm": "B_refined"}
            save_calls = 0

            def changing_header_save_file(tensors, filename, metadata=None):
                nonlocal save_calls
                save_calls += 1
                changed_metadata = dict(metadata or {})
                changed_metadata["serialization_call"] = str(save_calls)
                return real_save_file(tensors, filename, metadata=changed_metadata)

            with patch("safetensors.torch.save_file", side_effect=changing_header_save_file) as save_file_mock:
                e7_module._serialize_safetensors(fork_source, fork_state, fork_metadata)
                e7_module._serialize_safetensors(refined_source, refined_state, refined_metadata)
                fork_file_sha = _sha256_file(fork_source)

                repeat_path = root / "fork_repeat.safetensors"
                e7_module._serialize_safetensors(repeat_path, fork_state, fork_metadata)
                self.assertNotEqual(_sha256_file(repeat_path), fork_file_sha)
                calls_before_artifact_write = save_file_mock.call_count

                input_digests = {}
                revision = "a" * 40
                config = {
                    "format": "r06a_wave2_e7_config_v1",
                    "experiment_id": "E7a",
                    "outer_fold": 0,
                    "base_model_revision": revision,
                    "input_digests": input_digests,
                }
                artifact_dir = root / "outer_0"
                _write_fold_artifacts(
                    directory=artifact_dir,
                    variant="E7a",
                    fold=0,
                    attempt_id="copy_probe_123456",
                    config_digest="c" * 64,
                    base_revision=revision,
                    seed=123,
                    input_digests=input_digests,
                    fork_sha256=fork_file_sha,
                    config=config,
                    prediction_bytes=b"synthetic parquet payload",
                    report={},
                    fork_state=fork_state,
                    refined_state=refined_state,
                    fork_checkpoint_path=fork_source,
                    refined_checkpoint_path=refined_source,
                )
                self.assertEqual(save_file_mock.call_count, calls_before_artifact_write)

            fork_dest = artifact_dir / "arm_a_fork.safetensors"
            refined_dest = artifact_dir / "arm_b_refined.safetensors"
            self.assertEqual(_sha256_file(fork_dest), fork_file_sha)
            self.assertEqual(_sha256_file(fork_dest), _sha256_file(fork_source))
            self.assertEqual(_sha256_file(refined_dest), _sha256_file(refined_source))
            self.assertEqual(list(artifact_dir.glob(".*.tmp")), [])

            with self.assertRaises(DataContractError):
                _copy_immutable_checkpoint(refined_source, fork_dest)
            self.assertEqual(_sha256_file(fork_dest), fork_file_sha)

            missing_source = root / "missing.safetensors"
            with self.assertRaises(DataContractError):
                _copy_immutable_checkpoint(missing_source, root / "missing_dest.safetensors")

    def test_copy_immutable_checkpoint_rejects_source_symlink(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            source = root / "checkpoint.safetensors"
            source.write_bytes(b"valid source bytes")
            source_link = root / "checkpoint_link.safetensors"
            source_link.symlink_to(source)
            dest = root / "copied.safetensors"

            with self.assertRaises(DataContractError):
                _copy_immutable_checkpoint(source_link, dest)

            self.assertFalse(dest.exists())
            self.assertEqual(source.read_bytes(), b"valid source bytes")

    def test_copy_immutable_checkpoint_rejects_dangling_destination_symlink(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            source = root / "checkpoint.safetensors"
            source.write_bytes(b"valid source bytes")
            missing_target = root / "not_created.safetensors"
            dest_link = root / "dangling.safetensors"
            dest_link.symlink_to(missing_target)

            with self.assertRaises(DataContractError):
                _copy_immutable_checkpoint(source, dest_link)

            self.assertTrue(dest_link.is_symlink())
            self.assertEqual(dest_link.readlink(), missing_target)
            self.assertFalse(missing_target.exists())

    def test_copy_immutable_checkpoint_translates_atomic_destination_creation_race(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            source = root / "checkpoint.safetensors"
            source.write_bytes(b"valid source bytes")
            dest = root / "raced.safetensors"
            racing_bytes = b"created concurrently"
            real_open = e7_module.os.open

            def create_destination_before_exclusive_open(path, flags, *args):
                if Path(path) == dest and flags & e7_module.os.O_CREAT:
                    dest.write_bytes(racing_bytes)
                return real_open(path, flags, *args)

            with patch.object(e7_module.os, "open", side_effect=create_destination_before_exclusive_open):
                with self.assertRaises(DataContractError):
                    _copy_immutable_checkpoint(source, dest)

            self.assertEqual(dest.read_bytes(), racing_bytes)
            self.assertEqual(source.read_bytes(), b"valid source bytes")

    def test_copy_immutable_checkpoint_allows_trusted_symlink_mount_root(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            real_vol = root / "real_vol"
            real_vol.mkdir()
            fake_vol = root / "fake_vol"
            fake_vol.symlink_to(real_vol, target_is_directory=True)
            state = {"weight": torch.arange(6, dtype=torch.float32).reshape(2, 3)}

            outside_source = root / "source_outside_vol.safetensors"
            save_file(state, str(outside_source))

            root_destination = fake_vol / "root_checkpoint.safetensors"
            _copy_immutable_checkpoint(
                outside_source,
                root_destination,
                trusted_mount_roots=(fake_vol,),
            )
            self.assertEqual(_sha256_file(root_destination), _sha256_file(outside_source))
            self.assertEqual(root_destination.read_bytes(), outside_source.read_bytes())

            deep_destination = fake_vol / "runs" / "fold_0" / "arm_a_fork.safetensors"
            _copy_immutable_checkpoint(
                outside_source,
                deep_destination,
                trusted_mount_roots=(fake_vol,),
            )
            self.assertEqual(_sha256_file(deep_destination), _sha256_file(outside_source))
            self.assertEqual(deep_destination.read_bytes(), outside_source.read_bytes())

            inside_source = fake_vol / "inputs" / "source_inside_vol.safetensors"
            inside_source.parent.mkdir(parents=True)
            save_file(state, str(inside_source))
            inside_destination = fake_vol / "runs" / "fold_1" / "arm_a_fork.safetensors"
            _copy_immutable_checkpoint(
                inside_source,
                inside_destination,
                trusted_mount_roots=(fake_vol,),
            )
            self.assertEqual(_sha256_file(inside_destination), _sha256_file(inside_source))
            self.assertEqual(inside_destination.read_bytes(), inside_source.read_bytes())

    def test_copy_immutable_checkpoint_rejects_symlink_below_trusted_mount_root(self):
        from safetensors.torch import save_file

        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            real_vol = root / "real_vol"
            real_vol.mkdir()
            fake_vol = root / "fake_vol"
            fake_vol.symlink_to(real_vol, target_is_directory=True)
            real_dir = root / "other_dir"
            real_dir.mkdir()
            runs = fake_vol / "runs"
            runs.mkdir()
            link_dir = runs / "link_dir"
            link_dir.symlink_to(real_dir, target_is_directory=True)
            source = root / "checkpoint.safetensors"
            save_file({"weight": torch.ones(2)}, str(source))
            dest = link_dir / "arm_a_fork.safetensors"

            with self.assertRaisesRegex(DataContractError, "symlink"):
                _copy_immutable_checkpoint(
                    source,
                    dest,
                    trusted_mount_roots=(fake_vol,),
                )

            self.assertFalse((real_dir / dest.name).exists())

    def test_legacy_manifest_with_matching_corrupt_safetensors_fails_verification_and_cache(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            cache_root = Path(temporary) / "models" / "r06a_e7"
            config = VARIANTS["E7a"]
            revision = str(config["pinned_revision"])
            model_root = cache_root / str(config["key"])
            local_dir = model_root / revision
            local_dir.mkdir(parents=True)
            (local_dir / "config.json").write_text("{}", encoding="utf-8")
            (local_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
            corrupt_weights = local_dir / "model.safetensors"
            corrupt_weights.write_bytes(b"truncated legacy safetensors")

            files = _model_file_entries(local_dir)
            corrupt_entry = next(item for item in files if item["path"] == "model.safetensors")
            self.assertEqual(corrupt_entry["sha256"], _sha256_file(corrupt_weights))
            self.assertEqual(corrupt_entry["size_bytes"], corrupt_weights.stat().st_size)
            record = {
                "format": "r06a_e7_hf_snapshot_manifest_v1",
                "variant": "E7a",
                "repo_id": str(config["repo_id"]),
                "requested_revision": revision,
                "resolved_commit_sha": revision,
                "local_dir": local_dir.as_posix(),
                "files": files,
                "files_manifest_sha256": _sha256_bytes(_canonical_json_bytes(files)),
                **_scope_metadata(),
            }
            manifest_path = model_root / f"{revision}-manifest.json"
            manifest_path.write_text(json.dumps(record), encoding="utf-8")

            with self.assertRaises(DataContractError):
                _verify_model_manifest(record)

            snapshot_calls = []

            class FakeHfApi:
                def model_info(self, repo_id, revision):
                    return SimpleNamespace(sha=revision)

            def unexpected_snapshot_download(**kwargs):
                snapshot_calls.append(kwargs)
                raise AssertionError("complete local snapshot should not be downloaded")

            def redirected_path(value):
                if str(value) == "/vol/models/r06a_e7":
                    return cache_root
                return Path(value)

            fake_huggingface_hub = SimpleNamespace(
                HfApi=FakeHfApi,
                snapshot_download=unexpected_snapshot_download,
            )
            with patch.dict("sys.modules", {"huggingface_hub": fake_huggingface_hub}), patch.object(
                e7_module, "Path", new=redirected_path
            ), patch.object(e7_module, "_cpu_import_smoke_check", return_value={"status": "PASS"}), patch.object(
                e7_module.torch.cuda, "is_available", return_value=False
            ):
                with self.assertRaises(DataContractError):
                    _cache_e7_models_remote()
            self.assertEqual(snapshot_calls, [])

    def test_pytorch_bin_conversion_rejects_non_mapping_and_non_tensor_payloads(self):
        for payload in ([torch.tensor([1])], {"weight": "not a tensor"}):
            with self.subTest(payload_type=type(payload).__name__), tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
                local_dir = Path(temporary)
                torch.save(payload, local_dir / "pytorch_model.bin")
                with self.assertRaises(DataContractError):
                    _ensure_safetensors_weights(local_dir)

    def test_cache_repairs_existing_unmanifested_pytorch_snapshot_without_touching_source(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            cache_root = Path(temporary) / "models" / "r06a_e7"
            revision_by_repo = {
                str(config["repo_id"]): str(config["pinned_revision"] or "b" * 40)
                for config in VARIANTS.values()
            }

            # Two already usable snapshots keep the simulated cache focused on
            # the existing, partial BGE-M3 directory.
            for variant in ("E7a", "E7c"):
                config = VARIANTS[variant]
                local_dir = cache_root / str(config["key"]) / revision_by_repo[str(config["repo_id"])]
                local_dir.mkdir(parents=True)
                (local_dir / "config.json").write_text("{}", encoding="utf-8")
                (local_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
                (local_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
                from safetensors.torch import save_file

                save_file({"weight": torch.ones(1)}, str(local_dir / "model.safetensors"))

            bge_config = VARIANTS["E7b"]
            bge_dir = cache_root / str(bge_config["key"]) / revision_by_repo[str(bge_config["repo_id"])]
            bge_dir.mkdir(parents=True)
            (bge_dir / "config.json").write_text("{}", encoding="utf-8")
            bin_path = bge_dir / "pytorch_model.bin"
            torch.save({"weight": torch.arange(5, dtype=torch.float32)}, bin_path)
            original_bin_sha256 = _sha256_file(bin_path)
            snapshot_calls = []

            class FakeHfApi:
                def model_info(self, repo_id, revision):
                    return SimpleNamespace(sha=revision_by_repo[str(repo_id)])

            def fake_snapshot_download(**kwargs):
                snapshot_calls.append(kwargs)
                repaired_dir = Path(kwargs["local_dir"])
                (repaired_dir / "tokenizer_config.json").write_text("{}", encoding="utf-8")
                (repaired_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
                return str(repaired_dir)

            def redirected_path(value):
                if str(value) == "/vol/models/r06a_e7":
                    return cache_root
                return Path(value)

            fake_huggingface_hub = SimpleNamespace(
                HfApi=FakeHfApi,
                snapshot_download=fake_snapshot_download,
            )
            fake_volume = SimpleNamespace(commit=lambda: None)
            with patch.dict("sys.modules", {"huggingface_hub": fake_huggingface_hub}), patch.object(
                e7_module, "Path", new=redirected_path
            ), patch.object(e7_module, "_cpu_import_smoke_check", return_value={"status": "PASS"}), patch.object(
                e7_module, "_modal_volume", return_value=fake_volume
            ), patch.object(e7_module.torch.cuda, "is_available", return_value=False):
                result = _cache_e7_models_remote()

            self.assertEqual(result["status"], "VERIFIED_OR_DOWNLOADED")
            self.assertEqual(len(snapshot_calls), 1)
            self.assertEqual(snapshot_calls[0]["repo_id"], "BAAI/bge-m3")
            self.assertEqual(snapshot_calls[0]["revision"], revision_by_repo["BAAI/bge-m3"])
            self.assertEqual(snapshot_calls[0]["local_files_only"], False)
            self.assertEqual(snapshot_calls[0]["ignore_patterns"], [
                "onnx/*", "imgs/*", "*.onnx*", "tf_model.h5", "flax_model.msgpack",
                "rust_model.ot", "colbert_linear.pt", "sparse_linear.pt", "pytorch_model.bin",
            ])
            self.assertTrue(bin_path.is_file())
            self.assertEqual(_sha256_file(bin_path), original_bin_sha256)
            self.assertTrue((bge_dir / "model.safetensors").is_file())
            manifest_path = bge_dir.parent / f"{revision_by_repo['BAAI/bge-m3']}-manifest.json"
            record = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(record["weights_conversion"]["converted_from_pytorch_bin"], True)
            self.assertEqual(record["weights_conversion"]["source_pytorch_bin_sha256"], original_bin_sha256)
            self.assertTrue(_verify_model_manifest(record)["_verified"])

    def test_common_serialized_fork_hash_for_both_arms(self):
        torch.manual_seed(101)
        source = InstrumentedTinyEncoder()
        fork_state = normalize_checkpoint_state(source.state_dict())
        fork_hash_a = tensor_state_sha256(fork_state)

        arm_a = InstrumentedTinyEncoder()
        arm_b = InstrumentedTinyEncoder()
        restored = {name: tensor.float() if tensor.is_floating_point() else tensor for name, tensor in fork_state.items()}
        arm_a.load_state_dict(restored, strict=True)
        arm_b.load_state_dict(restored, strict=True)
        fork_hash_b = tensor_state_sha256(normalize_checkpoint_state(arm_b.state_dict()))

        self.assertEqual(fork_hash_a, fork_hash_b)
        self.assertEqual(tensor_state_sha256(normalize_checkpoint_state(arm_a.state_dict())), fork_hash_a)

    def test_native_head_captures_final_dropout_input_for_rdrop(self):
        torch.manual_seed(202)
        model = InstrumentedTinyEncoder()
        model.train()
        inputs = {"input_ids": torch.randint(0, 32, (4, 7))}
        features, final_dropout = _capture_native_classifier_input(model, inputs, discover=True)

        self.assertIs(final_dropout, model.final_dropout)
        self.assertEqual(tuple(features.shape), (4, 16))
        self.assertTrue(features.requires_grad)
        logits = multisample_dropout_logits(features, model.classifier, probability=0.15, samples=4)
        self.assertEqual(tuple(logits.shape), (4, 4, len(CANONICAL_LABELS)))

    def test_l2sp_anchor_is_detached_zero_at_fork_and_positive_after_displacement(self):
        torch.manual_seed(303)
        model = InstrumentedTinyEncoder()
        anchor = capture_l2sp_anchor(model)
        self.assertTrue(anchor)
        self.assertTrue(all(not tensor.requires_grad for tensor in anchor.values()))
        zero = float(l2sp_penalty(model, anchor).detach())
        self.assertAlmostEqual(zero, 0.0, places=7)

        with torch.no_grad():
            model.encoder.layer[0].weight[0, 0].add_(0.25)
        displaced = float(l2sp_penalty(model, anchor).detach())
        self.assertGreater(displaced, 0.0)

    def test_multisample_dropout_masks_are_independent_and_seed_reproducible(self):
        torch.manual_seed(404)
        classifier = nn.Linear(64, 5, bias=False)
        features = torch.ones(128, 64)

        torch.manual_seed(505)
        first = multisample_dropout_logits(features, classifier, probability=0.15, samples=4)
        torch.manual_seed(505)
        replay = multisample_dropout_logits(features, classifier, probability=0.15, samples=4)

        self.assertTrue(torch.equal(first, replay))
        self.assertFalse(torch.equal(first[0], first[1]))
        targets = torch.randint(0, 5, (128,))
        loss = rdrop_multisample_row_loss(first, replay, targets)
        self.assertTrue(torch.isfinite(loss).all())
        self.assertEqual(tuple(loss.shape), (128,))

    def test_llrd_uses_embedding_power_and_per_block_decay(self):
        model = InstrumentedTinyEncoder()
        rates = layerwise_learning_rates(model.named_parameters(), peak_lr=2e-5, decay=0.9)

        self.assertAlmostEqual(rates["encoder.layer.0.weight"], 2e-5 * 0.9)
        self.assertAlmostEqual(rates["encoder.layer.1.weight"], 2e-5)
        self.assertAlmostEqual(rates["embeddings.weight"], 2e-5 * 0.9**2)
        self.assertAlmostEqual(rates["classifier.weight"], 2e-5)

    def test_timing_prefix_samples_all_length_quartiles_reproducibly(self):
        bins = np.repeat(np.arange(4, dtype=np.int8), 32)
        first = _stratified_epoch_permutation(bins, epoch_seed=2, preflight_updates=4)
        replay = _stratified_epoch_permutation(bins, epoch_seed=2, preflight_updates=4)

        self.assertTrue(np.array_equal(first, replay))
        self.assertEqual(len(np.unique(first)), len(bins))
        self.assertEqual([int(bins[first[index * 32]]) for index in range(4)], [0, 1, 2, 3])

    def test_exact_d2_class_mass_and_tail_scaling(self):
        labels: list[str] = []
        external: list[bool] = []
        official_counts = {}
        external_counts = {}
        for index, label in enumerate(CANONICAL_LABELS):
            n_official = 1 + index % 3
            n_external = 1 + index % 4
            official_counts[label] = n_official
            external_counts[label] = n_external
            labels.extend([label] * n_official)
            external.extend([False] * n_official)
            labels.extend([label] * n_external)
            external.extend([True] * n_external)

        weights = compute_d2_weights(labels, external, canonical_labels=CANONICAL_LABELS)
        total_rows = len(labels)
        label_array = np.asarray(labels, dtype=object)
        external_array = np.asarray(external, dtype=bool)
        for label in CANONICAL_LABELS:
            class_mask = label_array == label
            official_mask = class_mask & ~external_array
            external_mask = class_mask & external_array
            self.assertAlmostEqual(float(weights[class_mask].sum(dtype=np.float64)), total_rows / 18.0, places=10)
            self.assertAlmostEqual(float(weights[official_mask].sum(dtype=np.float64)), 2.0 * total_rows / 54.0, places=10)
            self.assertAlmostEqual(float(weights[external_mask].sum(dtype=np.float64)), total_rows / 54.0, places=10)
            self.assertTrue(np.allclose(weights[external_mask], weights[external_mask][0], rtol=0, atol=0))
            self.assertAlmostEqual(float(weights[official_mask][0]), 2 * total_rows / (54 * official_counts[label]), places=12)
            self.assertAlmostEqual(float(weights[external_mask][0]), total_rows / (54 * external_counts[label]), places=12)

    def test_stage2_is_official_only_and_no_outer_k_id_enters_either_stage(self):
        official_train = [f"official-{index}" for index in range(12)]
        external = [f"external-{index}" for index in range(4)]
        outer_k = ["heldout-1", "heldout-2"]

        validate_stage_fit_scope("stage1", official_train + external, allowed_official_ids=official_train, external_ids=external)
        validate_stage_fit_scope("stage2", official_train, allowed_official_ids=official_train, external_ids=external)
        with self.assertRaises(DataContractError):
            validate_stage_fit_scope("stage2", official_train[:2] + external[:1], allowed_official_ids=official_train, external_ids=external)
        with self.assertRaises(DataContractError):
            validate_stage_fit_scope("stage1", official_train + outer_k, allowed_official_ids=official_train, external_ids=external)
        with self.assertRaises(DataContractError):
            validate_stage_fit_scope("stage2", official_train + outer_k, allowed_official_ids=official_train, external_ids=external)

    def test_wrong_float_dtype_checkpoint_is_rejected_and_integer_dtype_is_preserved(self):
        bad_state = {
            "weight": torch.ones(3, 4, dtype=torch.float32),
            "counter": torch.tensor(7, dtype=torch.int64),
        }
        with self.assertRaises(DataContractError):
            validate_checkpoint_dtypes(bad_state)

        safe_state = normalize_checkpoint_state(bad_state)
        self.assertEqual(safe_state["weight"].dtype, torch.bfloat16)
        self.assertEqual(safe_state["counter"].dtype, torch.int64)
        validate_checkpoint_dtypes(safe_state, reference_dtypes={"weight": torch.float32, "counter": torch.int64})

        injected_wrong_dtype = dict(safe_state)
        injected_wrong_dtype["weight"] = safe_state["weight"].float()
        with self.assertRaises(DataContractError):
            validate_checkpoint_dtypes(injected_wrong_dtype)

    def test_upload_byte_cap_is_strict_at_cap_minus_one_cap_and_cap_plus_one(self):
        self.assertEqual(account_upload_bytes([("synthetic.py", MAX_UPLOAD_BYTES - 1)]), MAX_UPLOAD_BYTES - 1)
        with self.assertRaises(UploadBudgetError):
            account_upload_bytes([("synthetic.py", MAX_UPLOAD_BYTES)])
        with self.assertRaises(UploadBudgetError):
            account_upload_bytes([("synthetic.py", MAX_UPLOAD_BYTES + 1)])
        with self.assertRaises(UploadBudgetError):
            # Duplicate transmission occurrences are counted independently.
            account_upload_bytes([("mount.py", MAX_UPLOAD_BYTES // 2), ("mount.py", MAX_UPLOAD_BYTES // 2)])

    def test_shared_image_accounting_counts_all_image_file_occurrences(self):
        total = account_image_upload_bytes({
            "cpu": [("src/whatsllm/module.py", 3)],
            "gpu": [("src/whatsllm/module.py", 3), ("data/approved.parquet", 5)],
        })
        self.assertEqual(total, 11)
        with self.assertRaises(UploadBudgetError):
            account_image_upload_bytes({
                "cpu": [("same.py", MAX_UPLOAD_BYTES // 2)],
                "gpu": [("same.py", MAX_UPLOAD_BYTES // 2)],
            })

    def test_modal_app_disables_implicit_source_mounts_and_image_path_is_explicit(self):
        calls = {}

        class FakeModal:
            @staticmethod
            def App(*args, **kwargs):
                calls["args"] = args
                calls["kwargs"] = kwargs
                return "fake-app"

        self.assertFalse(APP_INCLUDE_SOURCE)
        self.assertEqual(_create_modal_app(FakeModal), "fake-app")
        self.assertEqual(calls["args"], (APP_NAME,))
        self.assertEqual(calls["kwargs"], {"include_source": False})
        self.assertEqual(IMAGE_ENV["PYTHONPATH"], "/root/src:/root/src/whatsllm/experiments/r06a")

    def test_symlinked_approved_path_ancestor_is_rejected(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary) / "checkout"
            real_parent = root / "real_parent"
            real_parent.mkdir(parents=True)
            target = real_parent / "approved.bin"
            target.write_bytes(b"fixture")
            outside_parent = Path(temporary) / "outside_parent"
            outside_parent.mkdir()
            (root / "approved_parent").symlink_to(outside_parent, target_is_directory=True)
            with self.assertRaises(DataContractError):
                _assert_strict_file_path(root, "approved_parent/approved.bin", label="synthetic approved input")

    def test_project_root_resolution_checks_container_marker_then_safe_parent_walk(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            base = Path(temporary)
            container = base / "container_root"
            marker = container / "research/NTL-R06/artifacts/r06_split_assignments.csv"
            marker.parent.mkdir(parents=True)
            marker.write_text("prompt_id,fold\n", encoding="utf-8")
            module = base / "checkout/src/whatsllm/experiments/r06a/module.py"
            self.assertEqual(_resolve_project_root(module, container_root=container), container)

            local_root = base / "local_checkout"
            local_marker = local_root / "research/NTL-R06/artifacts/r06_split_assignments.csv"
            local_marker.parent.mkdir(parents=True)
            local_marker.write_text("prompt_id,fold\n", encoding="utf-8")
            local_module = local_root / "src/whatsllm/experiments/r06a/module.py"
            empty_container = base / "empty_container"
            empty_container.mkdir()
            self.assertEqual(_resolve_project_root(local_module, container_root=empty_container), local_root)

            with self.assertRaises(DataContractError):
                _resolve_project_root(base / "unrelated/deep/module.py", container_root=empty_container)

    def test_dev_prompt_fold_join_rejects_assignment_drift(self):
        import pandas as pd

        dev = pd.DataFrame({
            "id": ["id1", "id2", "id3", "id4"],
            "prompt_id": ["p1", "p1", "p2", "p2"],
            "r06_dev_fold": [0, 0, 1, 1],
        })
        assignments = pd.DataFrame({
            "id": ["id3", "id4", "id1", "id2", "outside"],
            "prompt_id": ["p2", "p2", "p1", "p1", "not-dev"],
            "fold": [1, 1, 0, 0, -1],
            "partition": ["dev_50", "dev_50", "dev_50", "dev_50", "holdout_legacy"],
        })
        _assert_dev_split_join(dev, assignments, expected_rows=4, expected_prompts=2)
        bad_prompt = assignments.copy()
        bad_prompt.loc[bad_prompt["id"] == "id1", "prompt_id"] = "wrong-prompt"
        with self.assertRaises(DataContractError):
            _assert_dev_split_join(dev, bad_prompt, expected_rows=4, expected_prompts=2)
        bad_fold = assignments.copy()
        bad_fold.loc[bad_fold["id"] == "id1", "fold"] = 1
        with self.assertRaises(DataContractError):
            _assert_dev_split_join(dev, bad_fold, expected_rows=4, expected_prompts=2)
        bad_id = assignments.copy()
        bad_id.loc[bad_id["id"] == "id1", "id"] = "unknown"
        with self.assertRaises(DataContractError):
            _assert_dev_split_join(dev, bad_id, expected_rows=4, expected_prompts=2)

    def test_worker_refuses_next_fold_when_actual_plus_projection_exceeds_remaining_budget(self):
        self.assertFalse(_variant_budget_allows_fold(
            remaining_variant_gpu_seconds=MAX_VARIANT_GPU_SECONDS,
            elapsed_variant_gpu_seconds=500,
            projected_next_fold_seconds=1501,
        ))
        self.assertTrue(_variant_budget_allows_fold(
            remaining_variant_gpu_seconds=MAX_VARIANT_GPU_SECONDS,
            elapsed_variant_gpu_seconds=500,
            projected_next_fold_seconds=1500,
        ))

    def test_pending_gpu_seconds_reserves_shutdown_time_for_each_remaining_chunk(self):
        reserve = INVOCATION_SHUTDOWN_RESERVE_SECONDS
        self.assertEqual(
            _pending_e7_gpu_seconds("E7a", 125.0, set(), remaining_chunks_for_variant=3),
            125.0 + 3 * reserve + 2 * (MAX_VARIANT_GPU_SECONDS + 3 * reserve),
        )
        self.assertEqual(
            _pending_e7_gpu_seconds("E7b", 400.0, set(), remaining_chunks_for_variant=2),
            400.0 + 2 * reserve + MAX_VARIANT_GPU_SECONDS + 3 * reserve,
        )
        self.assertEqual(
            _pending_e7_gpu_seconds("E7c", 75.0, set(), remaining_chunks_for_variant=0),
            75.0 + reserve,
        )

    def test_failed_remote_call_wall_time_is_debited(self):
        class FailedRemote:
            @staticmethod
            def with_options(**_kwargs):
                return FailedRemote

            @staticmethod
            def remote(*args, **kwargs):
                time.sleep(0.01)
                raise TimeoutError("synthetic remote timeout")

        result = _invoke_gpu_remote(
            FailedRemote,
            variant="E7a",
            folds=[1, 2],
            attempt_id="1234567890_0123456789",
            base_revision="a" * 40,
            remaining_variant_gpu_seconds=900.0,
        )
        self.assertEqual(result["status"], "REMOTE_CALL_FAILURE")
        self.assertGreaterEqual(result["gpu_invocation_wall_seconds"], 0.01)
        self.assertEqual(result["invocation_timeout_seconds"], 900)
        self.assertGreater(_gpu_seconds_recorded([result]), 0.0)

    def test_gpu_remote_binds_timeout_and_stops_without_modal_call_below_one_second(self):
        class FakeFunction:
            def __init__(self, response=None):
                self.response = response or {
                    "status": "CHUNK_COMMITTED",
                    "gpu_invocation_wall_seconds": 0.25,
                }
                self.timeout_options = []
                self.remote_calls = []

            def with_options(self, *, timeout):
                self.timeout_options.append(timeout)
                return self

            def remote(self, *args):
                self.remote_calls.append(args)
                return self.response

        for remaining, expected_timeout in ((2500.9, 2000), (149.9, 149)):
            with self.subTest(remaining=remaining):
                function = FakeFunction()
                result = _invoke_gpu_remote(
                    function,
                    variant="E7c",
                    folds=[0],
                    attempt_id="timeout_probe",
                    base_revision="a" * 40,
                    remaining_variant_gpu_seconds=remaining,
                )
                self.assertEqual(function.timeout_options, [expected_timeout])
                self.assertEqual(len(function.remote_calls), 1)
                self.assertEqual(result["invocation_timeout_seconds"], expected_timeout)
                self.assertEqual(result["status"], "CHUNK_COMMITTED")

        too_short = FakeFunction()
        result = _invoke_gpu_remote(
            too_short,
            variant="E7c",
            folds=[0],
            attempt_id="below_one_second",
            base_revision="a" * 40,
            remaining_variant_gpu_seconds=0.999,
        )
        self.assertEqual(result["status"], "TIMING_STOP")
        self.assertEqual(result["timing_stop"], {"reason": "invocation_timeout_below_one_second"})
        self.assertEqual(result["invocation_timeout_seconds"], 0)
        self.assertEqual(too_short.timeout_options, [])
        self.assertEqual(too_short.remote_calls, [])

        nonfinite = FakeFunction()
        result = _invoke_gpu_remote(
            nonfinite,
            variant="E7c",
            folds=[0],
            attempt_id="nonfinite_timeout",
            base_revision="a" * 40,
            remaining_variant_gpu_seconds=math.inf,
        )
        self.assertEqual(result["status"], "TIMING_STOP")
        self.assertEqual(nonfinite.timeout_options, [])
        self.assertEqual(nonfinite.remote_calls, [])

    def test_modal_gpu_remote_requires_timeout_options_when_modal_is_enabled(self):
        with patch.object(e7_module, "modal", SimpleNamespace(__version__="1.5.0")):
            with self.assertRaises(DataContractError):
                _invoke_gpu_remote(
                    SimpleNamespace(remote=lambda *_args: {"status": "CHUNK_COMMITTED"}),
                    variant="E7a",
                    folds=[0],
                    attempt_id="missing_with_options",
                    base_revision="a" * 40,
                    remaining_variant_gpu_seconds=10.0,
                )

    def test_credit_gate_uses_fresh_ui_balance_and_wave2_ledger_formula(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            ledger_path = root / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
            ledger_path.parent.mkdir(parents=True)
            ledger_path.write_text(json.dumps({
                "profiles": {
                    "modal_new_01": {
                        "status": "ACTIVE",
                        "real_ui_spent_usd": 13.85,
                        "wave2_real_spend_soft_stop_usd": 27.50,
                        "wave2_formula_budget_cap_usd": 10.50,
                    }
                },
                "jobs": [],
            }), encoding="utf-8")
            observed_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            with patch.dict("os.environ", {
                "WLLM_MODAL_CREDIT_OBSERVED_AT_UTC": observed_at,
                "WLLM_MODAL_REMAINING_CREDIT_USD": "16.15",
            }, clear=False):
                result = _credit_observation_from_environment(root=root)
            expected_pending_seconds = 3 * (
                MAX_VARIANT_GPU_SECONDS + 3 * INVOCATION_SHUTDOWN_RESERVE_SECONDS
            )
            self.assertEqual(result["pending_gpu_seconds"], expected_pending_seconds)
            self.assertAlmostEqual(result["projected_wave2_formula_usd"], expected_pending_seconds / 3600 * 1.99)
            self.assertLess(result["projected_wave2_real_spend_usd"], 27.50)

            ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
            ledger["wave2_formula_usd"] = 10.0
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            with patch.dict("os.environ", {
                "WLLM_MODAL_CREDIT_OBSERVED_AT_UTC": observed_at,
                "WLLM_MODAL_REMAINING_CREDIT_USD": "16.15",
            }, clear=False):
                with self.assertRaises(DataContractError):
                    _credit_observation_from_environment(root=root)

    def test_final_variant_sized_dispatch_is_blocked_near_both_wave2_caps(self):
        class FakeRemote:
            def __init__(self, result):
                self.result = result

            def remote(self, *args, **kwargs):
                return self.result

        cases = (
            {
                "name": "formula cap",
                "profile_spent": 13.85,
                "previous_formula": 9.4,
                "remaining_credit": 16.15,
                "remaining_variant_seconds": MAX_VARIANT_GPU_SECONDS,
                "expected_message": "exceeds $10.50",
            },
            {
                "name": "real soft stop",
                "profile_spent": 14.45,
                "previous_formula": 9.34,
                "remaining_credit": 15.55,
                "remaining_variant_seconds": MAX_VARIANT_GPU_SECONDS,
                "expected_message": "must remain < $27.50",
            },
        )
        for case in cases:
            with self.subTest(cap=case["name"]), tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
                root = Path(temporary)
                ledger_path = root / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
                ledger_path.parent.mkdir(parents=True)
                ledger_path.write_text(json.dumps({
                    "profiles": {
                        "modal_new_01": {
                            "status": "ACTIVE",
                            "real_ui_spent_usd": case["profile_spent"],
                            "wave2_real_spend_soft_stop_usd": 27.50,
                            "wave2_formula_budget_cap_usd": 10.50,
                        }
                    },
                    "wave2_formula_usd": case["previous_formula"],
                    "jobs": [],
                }), encoding="utf-8")
                observed_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
                revisions = {
                    "E7c": {"resolved_commit_sha": "a" * 40},
                }
                pending_seconds = e7_module._pending_e7_gpu_seconds(
                    "E7c",
                    case["remaining_variant_seconds"],
                    {"E7a", "E7b"},
                    remaining_chunks_for_variant=3,
                )
                worst_case_invocation_seconds = min(
                    int(e7_module.GPU_FUNCTION_OPTIONS["timeout"]),
                    math.floor(case["remaining_variant_seconds"]),
                ) + INVOCATION_SHUTDOWN_RESERVE_SECONDS
                worst_case_formula = case["previous_formula"] + worst_case_invocation_seconds / 3600 * 1.99
                worst_case_real_spend = case["profile_spent"] + worst_case_formula * OBSERVED_FORMULA_TO_REAL_MULTIPLIER
                self.assertGreaterEqual(pending_seconds, worst_case_invocation_seconds)
                if case["name"] == "formula cap":
                    self.assertGreater(worst_case_formula, 10.50)
                    self.assertLess(worst_case_real_spend, 27.50)
                else:
                    self.assertLess(worst_case_formula, 10.50)
                    self.assertGreaterEqual(worst_case_real_spend, 27.50)
                gpu_dispatch = patch.object(e7_module, "_invoke_gpu_remote")
                with patch.dict("os.environ", {
                    "WLLM_MODAL_CREDIT_OBSERVED_AT_UTC": observed_at,
                    "WLLM_MODAL_REMAINING_CREDIT_USD": str(case["remaining_credit"]),
                }, clear=False), patch.object(
                    e7_module, "PROJECT_ROOT", root
                ), patch.object(
                    e7_module, "modal", SimpleNamespace(__version__=e7_module.EXPECTED_MODAL_VERSION)
                ), patch.object(
                    e7_module, "VARIANTS", {"E7c": e7_module.VARIANTS["E7c"]}
                ), patch.object(
                    e7_module, "cache_e7_models", FakeRemote({"status": "VERIFIED_OR_DOWNLOADED", "models": revisions})
                ), patch.object(
                    e7_module, "preflight_e7_volume", FakeRemote({"status": "READY"})
                ), patch.object(
                    e7_module, "_image_upload_records", return_value={"shared": []}
                ), patch.object(
                    e7_module, "account_image_upload_bytes", return_value=0
                ), patch.object(
                    e7_module, "_pending_e7_gpu_seconds", wraps=e7_module._pending_e7_gpu_seconds
                ) as pending_budget, patch.object(
                    e7_module, "_append_cost_ledger"
                ), gpu_dispatch as dispatch, patch.object(
                    e7_module, "_verify_modal_drained", return_value={"status": "VERIFIED", "verified": True}
                ):
                    result = _run_modal_job()

                self.assertEqual(len(result["gpu_invocations"]), 1)
                self.assertEqual(result["gpu_invocations"][0]["status"], "CREDIT_STOP")
                self.assertEqual(result["gpu_invocations"][0]["variant"], "E7c")
                self.assertIn(case["expected_message"], result["gpu_invocations"][0]["failure_message"])
                pending_budget.assert_called_once_with(
                    "E7c",
                    MAX_VARIANT_GPU_SECONDS,
                    set(),
                    remaining_chunks_for_variant=3,
                )
                self.assertEqual(
                    _pending_e7_gpu_seconds(
                        "E7c",
                        MAX_VARIANT_GPU_SECONDS,
                        {"E7a", "E7b"},
                        remaining_chunks_for_variant=3,
                    ),
                    MAX_VARIANT_GPU_SECONDS + 3 * INVOCATION_SHUTDOWN_RESERVE_SECONDS,
                )
                dispatch.assert_not_called()

    def test_credit_gate_rejects_nonfinite_inputs_and_debits_post_observation_ledger_spend(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            ledger_path = root / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
            ledger_path.parent.mkdir(parents=True)
            observed = datetime.now(timezone.utc).replace(microsecond=0)
            completed = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            ledger_path.write_text(json.dumps({
                "profiles": {
                    "modal_new_01": {
                        "status": "ACTIVE",
                        "real_ui_spent_usd": 13.85,
                        "wave2_real_spend_soft_stop_usd": 27.50,
                        "wave2_formula_budget_cap_usd": 10.50,
                    }
                },
                "jobs": [{
                    "job_id": "r06a_wave2_prior",
                    "wave": "W2",
                    "end_time_iso": completed,
                    "formula_cost_usd": 0.4,
                    "estimated_cost_with_15_percent_reserve_usd": 0.46,
                }],
            }), encoding="utf-8")
            env = {
                "WLLM_MODAL_CREDIT_OBSERVED_AT_UTC": observed.isoformat().replace("+00:00", "Z"),
                "WLLM_MODAL_REMAINING_CREDIT_USD": "16.15",
            }
            with patch.dict("os.environ", env, clear=False):
                result = _credit_observation_from_environment(root=root, pending_gpu_seconds=0.0)
            self.assertAlmostEqual(result["ledger_spend_since_observation_usd"], 0.575)
            self.assertAlmostEqual(result["remaining_credit_usd"], 15.575)

            for nonfinite in ("NaN", "Infinity", "-Infinity"):
                with patch.dict("os.environ", {
                    **env,
                    "WLLM_MODAL_REMAINING_CREDIT_USD": nonfinite,
                }, clear=False):
                    with self.assertRaises(DataContractError):
                        _credit_observation_from_environment(root=root, pending_gpu_seconds=0.0)

    def test_cross_track_jobs_and_runs_use_reserved_formula_times_125(self):
        self.assertEqual(OBSERVED_FORMULA_TO_REAL_MULTIPLIER, 1.25)
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            ledger_path = root / "research/NTL-R06A/artifacts/modal_cost_ledger.json"
            ledger_path.parent.mkdir(parents=True)
            observed = datetime.now(timezone.utc).replace(microsecond=0)
            completed = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            env = {
                "WLLM_MODAL_CREDIT_OBSERVED_AT_UTC": observed.isoformat().replace("+00:00", "Z"),
                "WLLM_MODAL_REMAINING_CREDIT_USD": "16.15",
            }
            for track in ("E6", "E7", "E8", "E9"):
                row = {
                    "job_id": f"r06a_wave2_{track.casefold()}_tiny",
                    "track": track,
                    "wave": "W2",
                    "end_time_utc": completed,
                    "formula_cost_usd": 0.20,
                    "estimated_cost_with_15_percent_reserve_usd": 0.25,
                }
                for collection in ("jobs", "runs"):
                    ledger_path.write_text(json.dumps({
                        "profiles": {"modal_new_01": {
                            "status": "ACTIVE",
                            "real_ui_spent_usd": 13.85,
                            "wave2_real_spend_soft_stop_usd": 27.50,
                            "wave2_formula_budget_cap_usd": 10.50,
                        }},
                        "jobs": [row] if collection == "jobs" else [],
                        "runs": [row] if collection == "runs" else [],
                    }), encoding="utf-8")
                    with patch.dict("os.environ", env, clear=False):
                        result = _credit_observation_from_environment(root=root, pending_gpu_seconds=0.0)
                    self.assertAlmostEqual(result["ledger_spend_since_observation_usd"], 0.3125)
                    self.assertAlmostEqual(result["remaining_credit_usd"], 16.15 - 0.3125)

            # Exact shared (job_id, timestamp) mirrors are counted once; distinct
            # jobs or timestamps remain separate ledger spend.
            ledger_path.write_text(json.dumps({
                "profiles": {"modal_new_01": {
                    "status": "ACTIVE",
                    "real_ui_spent_usd": 13.85,
                    "wave2_real_spend_soft_stop_usd": 27.50,
                    "wave2_formula_budget_cap_usd": 10.50,
                }},
                "jobs": [row],
                "runs": [row],
            }), encoding="utf-8")
            with patch.dict("os.environ", env, clear=False):
                result = _credit_observation_from_environment(root=root, pending_gpu_seconds=0.0)
            self.assertAlmostEqual(result["ledger_spend_since_observation_usd"], 0.3125)

            for field, value in (("real_ui_spent_usd", float("nan")), ("real_ui_remaining_credit_usd", float("inf"))):
                ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
                ledger["profiles"]["modal_new_01"][field] = value
                ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
                with patch.dict("os.environ", env, clear=False):
                    with self.assertRaises(DataContractError):
                        _credit_observation_from_environment(root=root, pending_gpu_seconds=0.0)

    def test_modal_drain_check_runs_both_read_only_json_commands_and_verifies_zero(self):
        outputs = [
            subprocess.CompletedProcess(["modal", "container", "list", "--json"], 0, "[]", ""),
            subprocess.CompletedProcess(["modal", "app", "list", "--json"], 0, '{"apps": []}', ""),
        ]
        with patch("whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.shutil.which", return_value="/usr/bin/modal"), patch(
            "whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.subprocess.run",
            side_effect=outputs,
        ) as run:
            result = _verify_modal_drained()
        self.assertEqual(result["status"], "VERIFIED_ZERO_ACTIVE_CONTAINERS_AND_APPS")
        self.assertTrue(result["verified"])
        self.assertEqual(result["active_container_count"], 0)
        self.assertEqual(result["deployed_e7_app_count"], 0)
        self.assertEqual(result["non_caller_active_e7_app_count"], 0)
        self.assertEqual(result["ephemeral_caller_apps_pending_cli_exit"], 0)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[0].args[0], ["/usr/bin/modal", "container", "list", "--json"])
        self.assertEqual(run.call_args_list[1].args[0], ["/usr/bin/modal", "app", "list", "--json"])
        self.assertTrue(all(call.kwargs["timeout"] >= 30.0 for call in run.call_args_list))
        self.assertEqual(result["timeout_seconds"], 90.0)
        self.assertEqual(result["per_cli_attempt_timeout_seconds"], 45.0)
        self.assertTrue(all(call.kwargs["check"] is False for call in run.call_args_list))

    def test_modal_drain_check_reports_a_bounded_timeout_cleanly(self):
        with patch("whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.shutil.which", return_value="modal"), patch(
            "whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.subprocess.run",
            side_effect=subprocess.TimeoutExpired(["modal", "container", "list", "--json"], 45.0),
        ) as run:
            result = _verify_modal_drained()
        self.assertEqual(result["status"], "DRAIN_CHECK_TIMEOUT")
        self.assertFalse(result["verified"])
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all(call.kwargs["timeout"] >= 30.0 for call in run.call_args_list))

    def test_post_exit_allows_stopped_zero_task_rows_and_rejects_active_or_task_bearing_rows(self):
        container = subprocess.CompletedProcess(["modal", "container", "list", "--json"], 0, "[]", "")

        def verify_row(row):
            app = subprocess.CompletedProcess(["modal", "app", "list", "--json"], 0, json.dumps({"apps": [row]}), "")
            with patch("whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.shutil.which", return_value="modal"), patch(
                "whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.subprocess.run",
                side_effect=[container, app],
            ):
                return _verify_modal_drained(post_exit=True)

        stopped = verify_row({"name": APP_NAME, "state": "stopped", "tasks": 0})
        self.assertTrue(stopped["verified"])
        self.assertEqual(stopped["active_container_count"], 0)

        for row in (
            {"name": APP_NAME, "state": "ephemeral", "tasks": 0},
            {"name": APP_NAME, "state": "running", "tasks": 0},
            {"name": APP_NAME, "state": "deployed", "tasks": 0},
            {"name": APP_NAME, "state": "stopped", "tasks": 1},
            {"name": APP_NAME, "state": "stopped", "tasks": 0, "is_deployed": True},
        ):
            result = verify_row(row)
            self.assertFalse(result["verified"], row)

        app = subprocess.CompletedProcess(["modal", "app", "list", "--json"], 0, json.dumps({
            "apps": [{"name": APP_NAME, "state": "ephemeral"}],
        }), "")
        with patch("whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.shutil.which", return_value="modal"), patch(
            "whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.subprocess.run",
            side_effect=[container, app],
        ):
            during_modal_run = _verify_modal_drained()
        self.assertTrue(during_modal_run["verified"])
        self.assertEqual(during_modal_run["ephemeral_caller_apps_pending_cli_exit"], 1)

    def test_modal_orchestrator_runs_drain_finally_after_preflight_error(self):
        class WrongVersionModal:
            __version__ = "0.0.0"

        expected_drain = {"status": "DRAIN_CHECK_FAILED", "verified": False}
        with patch("whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement.modal", WrongVersionModal), patch(
            "whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement._append_cost_ledger"
        ), patch(
            "whatsllm.experiments.r06a.modal_r06a_wave2_e7_encoder_refinement._verify_modal_drained",
            return_value=expected_drain,
        ) as drain:
            result = _run_modal_job()
        self.assertEqual(result["orchestration_failure"]["failure_type"], "RuntimeError")
        self.assertEqual(result["container_drain_check"], expected_drain)
        drain.assert_called_once_with()

    def test_modal_orchestrator_continues_variants_after_timing_stop_but_halts_on_credit_stop(self):
        class FakeRemote:
            def __init__(self, result):
                self.result = result

            def remote(self, *args, **kwargs):
                return self.result

        revisions = {
            variant: {"resolved_commit_sha": hex(ord(variant[-1]))[2:] * 40}
            for variant in ("E7a", "E7b", "E7c")
        }
        cache_result = {"status": "VERIFIED_OR_DOWNLOADED", "models": revisions}
        preflight_result = {"status": "READY"}
        drain_result = {"status": "VERIFIED", "verified": True}

        def run_scenario(*, credit_stops):
            invoked_variants = []

            def invoke_gpu(_handle, *, variant, folds, **_kwargs):
                invoked_variants.append(variant)
                return {
                    "status": "TIMING_STOP",
                    "variant": variant,
                    "folds": list(folds),
                    "failure_type": "TimingGateStop",
                    "failure_message": "synthetic timing stop",
                    "gpu_invocation_wall_seconds": 0.1,
                }

            credit_mock = patch.object(
                e7_module,
                "_credit_observation_from_environment",
                side_effect=DataContractError("synthetic credit stop") if credit_stops else None,
                return_value=None if credit_stops else {"status": "OK"},
            )
            with patch.object(e7_module, "modal", SimpleNamespace(__version__=e7_module.EXPECTED_MODAL_VERSION)), patch.object(
                e7_module, "cache_e7_models", FakeRemote(cache_result)
            ), patch.object(
                e7_module, "preflight_e7_volume", FakeRemote(preflight_result)
            ), patch.object(
                e7_module, "_image_upload_records", return_value={"shared": []}
            ), patch.object(
                e7_module, "account_image_upload_bytes", return_value=0
            ), patch.object(
                e7_module, "_pending_e7_gpu_seconds", return_value=1000.0
            ), credit_mock, patch.object(
                e7_module, "_invoke_gpu_remote", side_effect=invoke_gpu
            ) as invoke_mock, patch.object(
                e7_module, "_append_cost_ledger"
            ), patch.object(
                e7_module, "_verify_modal_drained", return_value=drain_result
            ):
                result = _run_modal_job()
            return result, invoked_variants, invoke_mock

        timing_result, timing_variants, timing_mock = run_scenario(credit_stops=False)
        self.assertEqual(timing_variants, ["E7a", "E7b", "E7c"])
        self.assertEqual(
            [item["variant"] for item in timing_result["gpu_invocations"]],
            ["E7a", "E7b", "E7c"],
        )
        self.assertEqual(timing_mock.call_count, 3)

        credit_result, credit_variants, credit_mock = run_scenario(credit_stops=True)
        self.assertEqual(credit_variants, [])
        self.assertEqual(credit_mock.call_count, 0)
        self.assertEqual(
            [(item["variant"], item["status"]) for item in credit_result["gpu_invocations"]],
            [("E7a", "CREDIT_STOP")],
        )

    def test_downloaded_artifacts_are_verified_in_both_local_trees_before_final_report(self):
        with tempfile.TemporaryDirectory(dir="/private/tmp") as temporary:
            root = Path(temporary)
            artifact_bytes = {
                "outer_0/fold_report.json": b'{"fold":0}',
                "aggregate/oof.parquet": b"synthetic-oof",
                "aggregate/timing.json": b'{"fold_wall_seconds":{"0":1}}',
                "aggregate/artifact_manifest.json": b'{"files":{}}',
                "aggregate/metrics.json": json.dumps({
                    "variant": "E7a",
                    "attempt_id": "1234567890_0123456789",
                    "config_digest": "d" * 64,
                    "registered_gate": {"status": "PASS"},
                }).encode("utf-8"),
            }
            bundle = {
                "status": "ARTIFACTS_EXPORTED",
                "variant": "E7a",
                "attempt_id": "1234567890_0123456789",
                "aggregate_status": "ALL_AGGREGATES_SEALED",
                "files": {
                    name: {"bytes": payload, "size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
                    for name, payload in artifact_bytes.items()
                },
            }
            download = _persist_downloaded_e7_artifacts(bundle, root=root)
            report = _write_final_comparison_report(download)
            self.assertEqual(report["status"], "WRITTEN_AFTER_DOWNLOAD")
            for base in (Path(download["run_directory"]), Path(download["research_artifacts_directory"])):
                self.assertTrue((base / "final_comparison.json").is_file())
                self.assertTrue((base / "aggregate/metrics.json").is_file())

    def test_oof_schema_and_metrics_adapter_use_prefixed_storage_bare_adapter(self):
        probabilities = np.zeros((1, len(CANONICAL_LABELS)), dtype=np.float64)
        probabilities[0, 0] = 1.0
        import pandas as pd

        frame = pd.DataFrame({
            "id": ["synthetic-id"],
            "prompt_id": ["synthetic-prompt"],
            "r06_dev_fold": [0],
            "model": [CANONICAL_LABELS[0]],
            "pred_model": [CANONICAL_LABELS[0]],
        })
        for index, label in enumerate(CANONICAL_LABELS):
            frame[f"prob_{label}"] = probabilities[:, index]
        metadata = {
            "training_scope": TRAINING_SCOPE,
            "competition_submission_scope_status": SUBMISSION_SCOPE,
            "r06_split_sha256": "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00",
            "experiment_id": "E7_synthetic",
            "label_order": json.dumps(list(CANONICAL_LABELS), separators=(",", ":")),
        }
        validate_oof_contract(frame, metadata, expected_rows=1, expected_fold=0)

        import pyarrow as pa
        import pyarrow.parquet as pq

        arrow_payload = _parquet_bytes(frame, experiment_id="E7_synthetic")
        arrow_table = pq.read_table(pa.BufferReader(arrow_payload))
        validate_oof_contract(arrow_table.to_pandas(), arrow_table.schema.metadata or {})
        self.assertEqual((arrow_table.schema.metadata or {}).get(b"experiment_id"), b"E7_synthetic")

        adapter = evaluation_probability_frame(["synthetic-id"], probabilities)
        self.assertEqual(list(adapter.columns), ["id", *CANONICAL_LABELS])
        self.assertEqual(adapter.iloc[0, 1:].tolist(), probabilities[0].tolist())

        wrong_metadata = dict(metadata)
        wrong_metadata.pop("competition_submission_scope_status")
        with self.assertRaises(DataContractError):
            validate_oof_contract(frame, wrong_metadata)


if __name__ == "__main__":
    unittest.main()
