"""Offline synthetic contracts for R06A Wave-2 E9."""
from __future__ import annotations

import inspect
import importlib.util
import json
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from whatsllm.schema import CANONICAL_LABELS
from whatsllm.experiments.r06a import modal_r06a_wave2_e9_nested_ensemble as e9

LINEAGE_ARTIFACT_PATH = ""
LINEAGE_ARTIFACT_SHA256 = ""
LINEAGE_MANIFEST_PATH = ""
LINEAGE_MANIFEST_SHA256 = ""


def synthetic_dev() -> object:
    import pandas as pd

    rows = []
    for prompt_index in range(50):
        for class_index, label in enumerate(CANONICAL_LABELS):
            rows.append({
                "id": f"dev-{prompt_index:02d}-{class_index:02d}",
                "prompt_id": f"prompt-{prompt_index:02d}",
                "r06_dev_fold": prompt_index // 10,
                "model": label,
            })
    return pd.DataFrame(rows)


def sha(character: str) -> str:
    return character * 64


def id_prompt_pairs(prompts: list[str]) -> list[tuple[str, str]]:
    wanted = set(prompts)
    return [
        (f"dev-{prompt_index:02d}-{class_index:02d}", f"prompt-{prompt_index:02d}")
        for prompt_index in range(50)
        if f"prompt-{prompt_index:02d}" in wanted
        for class_index in range(len(CANONICAL_LABELS))
    ]


def trusted_id_prompt() -> dict[str, str]:
    return dict(id_prompt_pairs([f"prompt-{index:02d}" for index in range(50)]))


def lineage_ancestor(
    fit_prompts: list[str],
    predicted_prompts: list[str],
    *,
    leaf: bool = False,
    member: str = "E8a",
    outer_fold: int = 0,
    inner_fold: int = 1,
) -> dict[str, object]:
    fit_pairs = id_prompt_pairs(fit_prompts)
    predicted_pairs = id_prompt_pairs(predicted_prompts)
    fit_digest = e9._canonical_prompt_digest(fit_prompts)
    predicted_digest = e9._canonical_prompt_digest(predicted_prompts)
    manifest_payload = {
        "member_run_id": member,
        "experiment_id": member,
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "fit_prompt_ids": fit_prompts,
        "fit_prompt_digest": fit_digest,
        "predicted_prompt_ids": predicted_prompts,
        "predicted_prompt_digest": predicted_digest,
        "oof_sha256": LINEAGE_ARTIFACT_SHA256,
        "artifact_sha256": LINEAGE_ARTIFACT_SHA256,
    }
    manifest_path = Path(LINEAGE_MANIFEST_PATH).parent / f"ancestor-{fit_digest[:12]}-{predicted_digest[:12]}.json"
    manifest_path.write_text(json.dumps(manifest_payload), encoding="utf-8")
    manifest_digest = e9._sha256_file(manifest_path)
    node: dict[str, object] = {
        "member_run_id": member,
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "fit_prompt_ids": fit_prompts,
        "predicted_prompt_ids": predicted_prompts,
        "fit_prompt_digest": fit_digest,
        "predicted_prompt_digest": predicted_digest,
        "fit_id_prompt_pairs": fit_pairs,
        "predicted_id_prompt_pairs": predicted_pairs,
        "fit_id_prompt_digest": e9._canonical_id_prompt_digest(fit_pairs),
        "predicted_id_prompt_digest": e9._canonical_id_prompt_digest(predicted_pairs),
        "artifact_sha256": LINEAGE_ARTIFACT_SHA256,
        "pinned_artifact_sha256": LINEAGE_ARTIFACT_SHA256,
        "artifact_path": LINEAGE_ARTIFACT_PATH,
        "upstream_manifest_path": manifest_path.as_posix(),
        "producer_config_sha256": sha("d"),
        "model_sha256": sha("e"),
        "upstream_manifest_sha256": manifest_digest,
        "label_free_shared": False,
        "upstream_manifests": [],
    }
    if not leaf:
        node["upstream_manifests"] = []
    else:
        node["feature_sha256"] = sha("8")
    return node


def lineage_manifest(
    *,
    member: str,
    oof_digest: str,
    outer_fold: int,
    inner_fold: int,
    fit_prompts: list[str],
    predicted_prompts: list[str],
    ancestor_fit: list[str] | None = None,
    sliced: bool = False,
    wrong_member_digest: str | None = None,
) -> dict[str, object]:
    ancestor_fit = ancestor_fit or fit_prompts[:24]
    ancestor_predictions = ancestor_fit[:4]
    leaf_fit = ancestor_fit[:18]
    leaf_predictions = ancestor_fit[4:6]
    leaf = lineage_ancestor(leaf_fit, leaf_predictions, leaf=True, member=member, outer_fold=outer_fold, inner_fold=inner_fold)
    ancestor = lineage_ancestor(ancestor_fit, ancestor_predictions, member=member, outer_fold=outer_fold, inner_fold=inner_fold)
    ancestor.update({"producer_config_sha256": sha("1"), "model_sha256": sha("2"), "upstream_manifests": [leaf]})
    fit_pairs = id_prompt_pairs(fit_prompts)
    predicted_pairs = id_prompt_pairs(predicted_prompts)
    return {
        "member_run_id": member,
        "member_oof_sha256": wrong_member_digest or oof_digest,
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "fit_prompt_ids": fit_prompts,
        "predicted_prompt_ids": predicted_prompts,
        "fit_prompt_digest": e9._canonical_prompt_digest(fit_prompts),
        "predicted_prompt_digest": e9._canonical_prompt_digest(predicted_prompts),
        "fit_id_prompt_pairs": fit_pairs,
        "predicted_id_prompt_pairs": predicted_pairs,
        "fit_id_prompt_digest": e9._canonical_id_prompt_digest(fit_pairs),
        "predicted_id_prompt_digest": e9._canonical_id_prompt_digest(predicted_pairs),
        "artifact_sha256": sha("9"),
        "pinned_artifact_sha256": sha("9"),
        "producer_config_sha256": sha("4"),
        "model_sha256": LINEAGE_ARTIFACT_SHA256,
        "producer_artifact_path": LINEAGE_ARTIFACT_PATH,
        "producer_artifact_sha256": LINEAGE_ARTIFACT_SHA256,
        "producer_manifest_path": LINEAGE_MANIFEST_PATH,
        "producer_manifest_sha256": LINEAGE_MANIFEST_SHA256,
        "label_order": list(CANONICAL_LABELS),
        "slice_of_global_oof": sliced,
        "upstream_manifests": [ancestor],
    }


def synthetic_group_logs(seed: int = 72) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    labels = np.tile(np.arange(len(CANONICAL_LABELS), dtype=np.int64), 40)
    prompts = np.repeat(np.asarray([f"train-{index:02d}" for index in range(40)], dtype=object), 18)
    logits = np.empty((3, len(labels), len(CANONICAL_LABELS)), dtype=np.float64)
    for family_index in range(3):
        value = rng.normal(0.0, 0.4, size=(len(labels), len(CANONICAL_LABELS)))
        value[np.arange(len(labels)), labels] += 0.35 + 0.10 * family_index
        logits[family_index] = value
    logs = logits - np.log(np.exp(logits - logits.max(axis=2, keepdims=True)).sum(axis=2, keepdims=True)) - logits.max(axis=2, keepdims=True)
    test_logits = rng.normal(0.0, 0.4, size=(3, 180, len(CANONICAL_LABELS)))
    test_logits[:, np.arange(180), np.tile(np.arange(len(CANONICAL_LABELS)), 10)] += 0.35
    test_logs = test_logits - np.log(np.exp(test_logits - test_logits.max(axis=2, keepdims=True)).sum(axis=2, keepdims=True)) - test_logits.max(axis=2, keepdims=True)
    return logs, labels, test_logs, prompts.tolist()


class E9UploadAndAdapterTests(unittest.TestCase):
    def test_modal_container_and_serialization_contract_is_strict(self):
        options = e9.MODAL_FUNCTION_OPTIONS
        self.assertTrue(options["single_use_containers"])
        self.assertEqual(options["min_containers"], 0)
        self.assertEqual(options["max_containers"], 1)
        self.assertEqual(options["scaledown_window"], 2)
        self.assertLessEqual(options["timeout"], 2700)
        self.assertFalse(options["include_source"])
        self.assertNotIn("allow_pickle", options)
        self.assertEqual(options["timeout"], e9.TIMEOUT_SECONDS)

    @unittest.skipUnless(importlib.util.find_spec("modal"), "Modal SDK is unavailable offline")
    def test_modal_app_and_decorator_register_without_unsupported_options(self):
        script = (
            "import importlib.util, pathlib, sys; "
            "p=pathlib.Path('src/whatsllm/experiments/r06a/modal_r06a_wave2_e9_nested_ensemble.py').resolve(); "
            "spec=importlib.util.spec_from_file_location('e9_modal_import_check', p); "
            "m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; spec.loader.exec_module(m); "
            "assert m._app.name == 'whatsllm-r06a-wave2-e9'; "
            "assert getattr(m, '_run_e9_remote', None) is not None; "
            "assert 'allow_pickle' not in m.MODAL_FUNCTION_OPTIONS; "
            "assert m.MODAL_FUNCTION_OPTIONS['include_source'] is False"
        )
        result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_upload_byte_cap_is_strict_for_cap_minus_one_cap_and_cap_plus_one(self):
        self.assertEqual(e9.account_upload_bytes([("src/whatsllm/tiny.py", e9.MAX_UPLOAD_BYTES - 1)]), e9.MAX_UPLOAD_BYTES - 1)
        with self.assertRaises(e9.UploadBudgetError):
            e9.account_upload_bytes([("src/whatsllm/tiny.py", e9.MAX_UPLOAD_BYTES)])
        with self.assertRaises(e9.UploadBudgetError):
            e9.account_upload_bytes([("src/whatsllm/tiny.py", e9.MAX_UPLOAD_BYTES + 1)])
        with self.assertRaises(e9.UploadBudgetError):
            e9.account_upload_bytes([
                ("src/whatsllm/shared.py", 4_999_999),
                ("src/whatsllm/shared.py", 5_000_001),
            ])

    def test_code_only_upload_accounting_rejects_run_and_non_python_mounts(self):
        for path in ("runs/model/oof.parquet", "src/whatsllm/weights.safetensors", "data/dev.parquet", "research/NTL-R06A/artifacts/r06_split_assignments.csv"):
            with self.subTest(path=path), self.assertRaises(e9.DataContractError):
                e9.account_upload_bytes([(path, 1)])

    def test_evaluator_label_adapter_is_id_plus_bare_canonical_labels(self):
        p = np.zeros((2, len(CANONICAL_LABELS)), dtype=np.float64)
        p[0, 0] = 1.0
        p[1, 1] = 1.0
        frame = e9.evaluation_probability_frame(["a", "b"], p)
        self.assertEqual(list(frame.columns), ["id", *CANONICAL_LABELS])
        self.assertEqual(frame["id"].tolist(), ["a", "b"])
        np.testing.assert_allclose(frame[list(CANONICAL_LABELS)].sum(axis=1), 1.0, atol=1e-12)

    def test_arrow_oof_scope_metadata_contains_required_fields(self):
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        payload = e9._parquet_bytes(pd.DataFrame({"id": ["synthetic"], "model": [CANONICAL_LABELS[0]]}), experiment_id="E9_test")
        table = pq.read_table(pa.BufferReader(payload))
        e9.validate_oof_scope_metadata(table.to_pandas(), table.schema.metadata or {}, experiment_id="E9_test", expected_rows=1)
        metadata = table.schema.metadata or {}
        self.assertEqual(metadata[b"training_scope"], b"LOCAL_RESEARCH_ONLY")
        self.assertEqual(metadata[b"competition_submission_scope_status"], b"NOT_SUBMISSION_CLEARED")
        self.assertEqual(metadata[b"r06_split_sha256"].decode(), e9.EXPECTED_SPLIT_SHA256)
        self.assertEqual(json.loads(metadata[b"label_order"].decode()), list(CANONICAL_LABELS))

    def test_authenticated_truth_joins_synthetic_projection_and_dev_split_strictly(self):
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq

        truth = synthetic_dev()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            projection_path = root / e9.DEV_PROJECTION_RELATIVE
            split_path = root / e9.SPLIT_ASSIGNMENTS_RELATIVE
            projection_path.parent.mkdir(parents=True)
            split_path.parent.mkdir(parents=True)
            split = truth[["id", "prompt_id", "r06_dev_fold"]].copy()
            split["partition"] = "dev_50"
            split[["id", "prompt_id", "partition", "r06_dev_fold"]].to_csv(split_path, index=False)
            split_digest = e9._sha256_file(split_path)
            table = pa.Table.from_pandas(truth, preserve_index=False).replace_schema_metadata({b"r06_split_sha256": split_digest.encode()})
            pq.write_table(table, projection_path)
            joined = e9._authenticated_dev_truth(
                root,
                expected_split_sha256=split_digest,
                expected_projection_sha256=e9._sha256_file(projection_path),
            )
            self.assertEqual(len(joined), 900)
            self.assertEqual(set(joined.columns), {"id", "prompt_id", "r06_dev_fold", "model"})
            self.assertEqual(set(joined["id"]), set(truth["id"]))

            split.loc[0, "prompt_id"] = "relabelled-prompt"
            split[["id", "prompt_id", "partition", "r06_dev_fold"]].to_csv(split_path, index=False)
            changed_digest = e9._sha256_file(split_path)
            table = pa.Table.from_pandas(truth, preserve_index=False).replace_schema_metadata({b"r06_split_sha256": changed_digest.encode()})
            pq.write_table(table, projection_path)
            with self.assertRaises(e9.DataContractError):
                e9._authenticated_dev_truth(
                    root,
                    expected_split_sha256=changed_digest,
                    expected_projection_sha256=e9._sha256_file(projection_path),
                )

    def test_all_legacy_schema_shapes_are_digest_pinned_and_replay_argmax(self):
        import pandas as pd
        import pyarrow as pa
        import pyarrow.parquet as pq
        from unittest.mock import patch

        truth = synthetic_dev()
        p = np.zeros((len(truth), len(CANONICAL_LABELS)), dtype=np.float64)
        p[np.arange(len(truth)), np.arange(len(truth)) % len(CANONICAL_LABELS)] = 1.0
        expected_pred = np.asarray(CANONICAL_LABELS, dtype=object)[p.argmax(axis=1)]
        self.assertEqual(len(e9.PINNED_WAVE1_OOF_SPECS), 13)
        selected = (
            "R06_D2_b03_p1p2_2to1",
            "R06_D2_modernbert_p1p2_2to1_l4",
            "E1a_modernbert_large_d2_512",
            "E2a_qwen3_4b_lora_d2_512",
            "M7B_tri_90_lr",
            "M7C0_byte_C0",
            "M7C1_qwen3_1p7b_C1n_l40s",
            "M7C2_qwen3_1p7b_discrim_l40s",
        )
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            run_root = root / "runs" / "NTL-R06A" / "frozen"
            run_root.mkdir(parents=True)
            previous_volume_root, previous_runs_root = e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT
            e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT = root, root / "runs"
            try:
                for experiment_id in selected:
                    pinned_spec = e9.PINNED_WAVE1_OOF_SPECS[
                        (experiment_id, e9.PINNED_WAVE1_OOF_SHA256[experiment_id])
                    ]
                    frame = truth.copy()
                    if not pinned_spec.get("allow_missing_pred_model"):
                        frame["pred_model"] = expected_pred
                    if pinned_spec.get("fold_alias"):
                        frame = frame.rename(columns={"r06_dev_fold": pinned_spec["fold_alias"]})
                    elif experiment_id in {"E1a_modernbert_large_d2_512"}:
                        frame["fold"] = frame["r06_dev_fold"]
                    if pinned_spec.get("indexed_probability_columns"):
                        for index in range(len(CANONICAL_LABELS)):
                            frame[f"prob_{index:02d}"] = p[:, index]
                    else:
                        for index, label in enumerate(CANONICAL_LABELS):
                            frame[f"prob_{label}"] = p[:, index]
                    metadata = {key.encode(): value.encode() for key, value in e9._scope_metadata().items()}
                    if not pinned_spec.get("allow_missing_experiment_id"):
                        metadata[b"experiment_id"] = experiment_id.encode()
                    if not pinned_spec.get("allow_missing_label_order"):
                        order = json.dumps(list(CANONICAL_LABELS))
                        metadata[b"label_order"] = order.encode()
                    if pinned_spec.get("json_quoted_metadata"):
                        for key in tuple(metadata):
                            metadata[key] = json.dumps(metadata[key].decode()).encode()
                    table = pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(metadata)
                    path = run_root / f"{experiment_id}.parquet"
                    pq.write_table(table, path)
                    digest = e9.PINNED_WAVE1_OOF_SHA256[experiment_id]
                    with patch.object(e9, "_sha256_file", return_value=digest):
                        loaded_frame, probabilities, actual_digest, _ = e9._load_oof(
                            path, experiment_id=experiment_id, expected_sha256=digest
                        )
                    self.assertEqual(actual_digest, digest)
                    np.testing.assert_allclose(probabilities, p, atol=1e-12)
                    self.assertIn("r06_dev_fold", loaded_frame.columns)
                    np.testing.assert_array_equal(loaded_frame["pred_model"].astype(str), expected_pred)
                    with patch.object(e9, "_sha256_file", return_value=digest):
                        with self.assertRaises(e9.DataContractError):
                            e9._load_oof(path, experiment_id=experiment_id, expected_sha256=None)
            finally:
                e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT = previous_volume_root, previous_runs_root

    def test_unpinned_legacy_schema_is_never_adapted_for_wave2(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        frame = synthetic_dev()
        p = np.full((len(frame), len(CANONICAL_LABELS)), 1.0 / len(CANONICAL_LABELS))
        for index, label in enumerate(CANONICAL_LABELS):
            frame[f"prob_{label}"] = p[:, index]
        frame = frame.rename(columns={"r06_dev_fold": "dev_fold"})
        metadata = {key.encode(): value.encode() for key, value in e9._scope_metadata().items()}
        metadata[b"experiment_id"] = b"W2_synthetic"
        metadata[b"label_order"] = json.dumps(list(CANONICAL_LABELS)).encode()
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            synthetic_path = root / "runs" / "w2" / "oof.parquet"
            synthetic_path.parent.mkdir(parents=True)
            pq.write_table(pa.Table.from_pandas(frame, preserve_index=False).replace_schema_metadata(metadata), synthetic_path)
            previous_volume_root, previous_runs_root = e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT
            e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT = root, root / "runs"
            try:
                with self.assertRaises(e9.DataContractError):
                    e9._load_oof(synthetic_path, experiment_id="W2_synthetic")
            finally:
                e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT = previous_volume_root, previous_runs_root

    def test_e6_short_producer_directories_require_manifest_and_arrow_identity(self):
        import pandas as pd

        run_id = "E6a_qwen3_8b_causal_fusion"
        truth = synthetic_dev()
        probabilities = np.full((len(truth), len(CANONICAL_LABELS)), 1.0 / len(CANONICAL_LABELS))
        truth["pred_model"] = CANONICAL_LABELS[0]
        for index, label in enumerate(CANONICAL_LABELS):
            truth[f"prob_{label}"] = probabilities[:, index]
        payload = e9._parquet_bytes(truth, experiment_id=run_id)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary)
            previous_volume_root, previous_runs_root = e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT
            e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT = root, root / "runs"
            try:
                config = sha("c")
                attempt = root / "runs" / "NTL-R06A" / "W2" / config / "e6a" / "attempt_syn001"
                attempt.mkdir(parents=True)
                oof_path = attempt / "oof.parquet"
                oof_path.write_bytes(payload)
                manifest = {
                    "experiment_id": run_id,
                    "variant": "e6a",
                    "attempt_id": "syn001",
                    "config_digest": config,
                    "files": {"oof.parquet": {"size_bytes": len(payload), "sha256": e9._sha256_bytes(payload)}},
                    **e9._scope_metadata(),
                }
                (attempt / "aggregate_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
                found_path, found = e9._discover_wave2_attempt(run_id, volume_runs_root=root / "runs")
                self.assertEqual(found_path, attempt)
                self.assertEqual(found["artifact_manifest_sha256"], e9._sha256_file(attempt / "aggregate_manifest.json"))
                self.assertEqual(found["aggregate_manifest_sha256"], found["artifact_manifest_sha256"])
                loaded, _, _, metadata = e9._load_oof(oof_path, experiment_id=run_id)
                self.assertEqual(len(loaded), 900)
                self.assertEqual(metadata[b"experiment_id"].decode(), run_id)
            finally:
                e9.VOLUME_ROOT, e9.VOLUME_RUNS_ROOT = previous_volume_root, previous_runs_root

    def test_dispatch_requires_fresh_ledger_and_records_failed_calls(self):
        manifest = e9.build_upload_manifest(ROOT)
        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary).resolve()
            ledger_path = root / e9.MODAL_COST_LEDGER_RELATIVE
            ledger_path.parent.mkdir(parents=True)
            ledger = {
                "format_version": "modal_cost_ledger_v1",
                "updated_at_iso": now.isoformat(),
                "profiles": {
                    e9.MODAL_PROFILE_NAME: {
                        "status": "ACTIVE",
                        "real_ui_observed_at_iso": now.isoformat(),
                        "real_ui_spent_usd": 10.0,
                        "real_ui_remaining_credit_usd": 20.0,
                        "conservative_cumulative_usd": 1.0,
                    }
                },
                "runs": [],
            }
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            headroom = e9._validate_dispatch_headroom(root, manifest)
            self.assertEqual(headroom["status"], "PASS")
            started = now.isoformat().replace("+00:00", "Z")
            e9._append_dispatch_cost_record(
                root,
                started_at=started,
                container_elapsed_seconds=4.0,
                call_status="FAILED",
                audit_only=False,
                headroom=headroom,
                error="synthetic remote failure",
            )
            recorded = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(recorded["runs"][-1]["status"], "FAILED")
            self.assertEqual(recorded["runs"][-1]["container_elapsed_seconds"], 4.0)
            reconciled = e9._validate_dispatch_headroom(root, manifest)
            self.assertGreater(reconciled["post_observation_spend_usd"], 0.0)
            self.assertLess(reconciled["real_credit_remaining_usd"], reconciled["observed_real_credit_remaining_usd"])
            recorded["updated_at_iso"] = (now - timedelta(seconds=86_500)).isoformat()
            ledger_path.write_text(json.dumps(recorded), encoding="utf-8")
            with self.assertRaises(e9.DataContractError):
                e9._validate_dispatch_headroom(root, manifest)

    def test_cross_track_cost_reconciliation_scans_jobs_and_runs_at_125_percent(self):
        self.assertEqual(e9.OBSERVED_FORMULA_TO_REAL_MULTIPLIER, 1.25)
        manifest = e9.build_upload_manifest(ROOT)
        now = datetime.now(timezone.utc)
        observed = now - timedelta(seconds=10)
        completed = now - timedelta(seconds=5)
        e8_record = {
            "track": "E8",
            "job_id": "e8-shared",
            "end_time_utc": completed.isoformat(),
            "formula_cost_usd": 0.20,
            "estimated_cost_with_15_percent_reserve_usd": 0.25,
        }
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary).resolve()
            ledger_path = root / e9.MODAL_COST_LEDGER_RELATIVE
            ledger_path.parent.mkdir(parents=True)
            for collection in ("jobs", "runs"):
                ledger = {
                    "updated_at_iso": now.isoformat(),
                    "profiles": {e9.MODAL_PROFILE_NAME: {
                        "status": "ACTIVE",
                        "observed_at_utc": observed.isoformat(),
                        "real_ui_spent_usd": 2.0,
                        "real_ui_remaining_credit_usd": 20.0,
                    }},
                    "jobs": [e8_record] if collection == "jobs" else [],
                    "runs": [e8_record] if collection == "runs" else [],
                }
                ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
                result = e9._dispatch_guard(root, manifest)
                self.assertAlmostEqual(result["post_observation_spend_usd"], 0.3125, places=12)
                self.assertAlmostEqual(result["real_credit_remaining_usd"], 20.0 - 0.3125, places=12)

            ledger = {
                "updated_at_iso": now.isoformat(),
                "profiles": {e9.MODAL_PROFILE_NAME: {
                    "status": "ACTIVE",
                    "observed_at_utc": observed.isoformat(),
                    "real_ui_spent_usd": 2.0,
                    "real_ui_remaining_credit_usd": 20.0,
                }},
                "jobs": [e8_record, {
                    "track": "E6", "job_id": "e6-distinct", "end_time_utc": completed.isoformat(),
                    "raw_gpu_formula_usd": 0.10, "gpu_formula_with_15pct_reserve_usd": 0.115,
                }],
                "runs": [dict(e8_record), {
                    "track": "E7", "task_id": "e7-distinct", "completed_at_utc": completed.isoformat(),
                    "estimated_cost_usd": 0.04,
                }, {
                    "track": "E9", "task_id": "e9-distinct", "start_time_iso": completed.isoformat(),
                    "formula_cost_usd": 0.02,
                }],
            }
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            reconciled = e9._dispatch_guard(root, manifest)
            expected = 0.3125 + (0.115 * 1.25) + (0.04 * 1.15 * 1.25) + (0.02 * 1.15 * 1.25)
            self.assertAlmostEqual(reconciled["post_observation_spend_usd"], expected, places=12)

    def test_bad_post_observation_ledger_cost_fails_closed(self):
        manifest = e9.build_upload_manifest(ROOT)
        now = datetime.now(timezone.utc)
        record_time = (now - timedelta(seconds=2)).isoformat()
        for bad_value in (float("nan"), float("inf"), -0.01):
            with self.subTest(bad_value=bad_value), tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
                root = Path(temporary).resolve()
                ledger_path = root / e9.MODAL_COST_LEDGER_RELATIVE
                ledger_path.parent.mkdir(parents=True)
                ledger_path.write_text(json.dumps({
                    "updated_at_iso": now.isoformat(),
                    "profiles": {e9.MODAL_PROFILE_NAME: {
                        "status": "ACTIVE",
                        "observed_at_utc": (now - timedelta(seconds=5)).isoformat(),
                        "real_ui_spent_usd": 2.0,
                        "real_ui_remaining_credit_usd": 20.0,
                    }},
                    "jobs": [{"job_id": "bad-cost", "end_time_utc": record_time, "formula_cost_usd": bad_value}],
                    "runs": [],
                }), encoding="utf-8")
                with self.assertRaises(e9.DataContractError):
                    e9._dispatch_guard(root, manifest)

    def test_remote_failure_still_checks_container_and_app_drain_and_records_cost(self):
        from unittest.mock import patch

        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary).resolve()
            for relative in e9.MODAL_CODE_FILES:
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, destination)
            ledger_path = root / e9.MODAL_COST_LEDGER_RELATIVE
            ledger_path.parent.mkdir(parents=True)
            ledger_path.write_text(json.dumps({
                "updated_at_iso": now.isoformat(),
                "profiles": {e9.MODAL_PROFILE_NAME: {
                    "status": "ACTIVE",
                    "real_ui_observed_at_iso": now.isoformat(),
                    "real_ui_spent_usd": 2.0,
                    "real_ui_remaining_credit_usd": 10.0,
                }},
                "runs": [],
            }), encoding="utf-8")

            class Remote:
                def remote(self, **kwargs):
                    raise RuntimeError("synthetic dispatch failure")

            with patch.object(e9, "_modal", object()), patch.object(e9, "_run_e9_remote", Remote(), create=True), patch.object(
                e9, "_modal_container_inventory", return_value=[]
            ) as container_list, patch.object(e9, "_modal_app_inventory", return_value=[]) as app_list:
                with self.assertRaisesRegex(RuntimeError, "synthetic dispatch failure"):
                    e9._dispatch_e9_remote(audit_only=False, root=root)
            self.assertEqual(container_list.call_count, 1)
            self.assertEqual(app_list.call_count, 1)
            recorded = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(recorded["runs"][-1]["status"], "FAILED")

    def test_dispatch_guard_error_still_runs_drain_finally(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary).resolve()
            for relative in e9.MODAL_CODE_FILES:
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, destination)
            with patch.object(e9, "_modal", object()), patch.object(
                e9, "_dispatch_guard", side_effect=e9.DataContractError("synthetic headroom denial")
            ), patch.object(e9, "_wait_for_modal_container_drain", return_value={"status": "DRAINED_PENDING_CLI_EXIT"}) as drain:
                with self.assertRaisesRegex(e9.DataContractError, "synthetic headroom denial"):
                    e9._dispatch_e9_remote(audit_only=False, root=root)
            self.assertEqual(drain.call_count, 1)

    def test_remote_success_runs_drain_finally_and_records_success_cost(self):
        from unittest.mock import patch

        now = datetime.now(timezone.utc)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporary:
            root = Path(temporary).resolve()
            for relative in e9.MODAL_CODE_FILES:
                destination = root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / relative, destination)
            ledger_path = root / e9.MODAL_COST_LEDGER_RELATIVE
            ledger_path.parent.mkdir(parents=True)
            ledger_path.write_text(json.dumps({
                "updated_at_iso": now.isoformat(),
                "profiles": {e9.MODAL_PROFILE_NAME: {
                    "status": "ACTIVE",
                    "observed_at_utc": now.isoformat(),
                    "real_ui_spent_usd": 2.0,
                    "real_ui_remaining_credit_usd": 10.0,
                }},
                "jobs": [],
                "runs": [],
            }), encoding="utf-8")

            class Remote:
                def remote(self, **kwargs):
                    return {"status": "SUCCEEDED", "container_elapsed_seconds": 3.0, "container_timing_cost_gate": {"status": "PASS"}}

            with patch.object(e9, "_modal", object()), patch.object(e9, "_run_e9_remote", Remote(), create=True), patch.object(
                e9, "_save_pullback_artifacts", return_value={}
            ), patch.object(e9, "_modal_container_inventory", return_value=[]), patch.object(
                e9, "_modal_app_inventory", return_value=[]
            ) as app_list:
                result = e9._dispatch_e9_remote(audit_only=False, root=root)
            self.assertEqual(result["status"], "SUCCEEDED")
            self.assertEqual(result["container_drain"]["status"], "DRAINED")
            self.assertEqual(app_list.call_count, 1)
            recorded = json.loads(ledger_path.read_text(encoding="utf-8"))
            self.assertEqual(recorded["runs"][-1]["status"], "SUCCEEDED")

    def test_drain_deadline_is_at_least_90_seconds_and_app_query_survives_container_failure(self):
        from unittest.mock import patch

        self.assertGreaterEqual(e9.MODAL_DRAIN_TIMEOUT_SECONDS, 90.0)
        self.assertGreaterEqual(e9.MODAL_CLI_ATTEMPT_TIMEOUT_SECONDS, 30.0)
        with patch.object(e9, "_modal_container_inventory", side_effect=e9.DataContractError("container list failed")) as containers, patch.object(
            e9, "_modal_app_inventory", return_value=[]
        ) as apps, patch.object(e9, "_drain_deadline_expired", return_value=True):
            with self.assertRaisesRegex(e9.DataContractError, "inventory_errors"):
                e9._wait_for_modal_container_drain()
        self.assertEqual(containers.call_count, 1)
        self.assertEqual(apps.call_count, 1)

    def test_post_exit_drain_accepts_terminal_zero_task_rows_and_rejects_active_rows(self):
        from unittest.mock import patch

        with patch.object(e9, "_modal_container_inventory", return_value=[]), patch.object(
            e9, "_modal_app_inventory", return_value=[{"app_name": e9.APP_NAME, "state": "stopped", "tasks": 0}]
        ):
            result = e9._wait_for_modal_container_drain(verify_post_exit=True)
        self.assertEqual(result["status"], "DRAINED")

        active_rows = (
            {"state": "ephemeral", "tasks": 0},
            {"state": "running", "tasks": 0},
            {"state": "deployed", "tasks": 0},
            {"state": "stopped", "tasks": 1},
            {"state": "stopped", "tasks": 0, "deployed": True},
            {"state": "stopped", "tasks": 0, "is_deployed": True},
            {"state": "stopped", "tasks": 0, "ephemeral": True},
            {"state": "stopped", "tasks": 0, "is_ephemeral": True},
        )
        for row in active_rows:
            with self.subTest(row=row), patch.object(e9, "_modal_container_inventory", return_value=[]), patch.object(
                e9, "_modal_app_inventory", return_value=[{"app_name": e9.APP_NAME, **row}]
            ), patch.object(e9, "_drain_deadline_expired", return_value=True):
                with self.assertRaisesRegex(
                    e9.DataContractError,
                    r"(deployed_e9_apps|ephemeral_e9_apps|other_active_e9_apps)=1",
                ):
                    e9._wait_for_modal_container_drain(verify_post_exit=True)

        with patch.object(e9, "_modal_container_inventory", return_value=[{"container_id": "active-container"}]), patch.object(
            e9, "_modal_app_inventory", return_value=[]
        ), patch.object(e9, "_drain_deadline_expired", return_value=True):
            with self.assertRaisesRegex(e9.DataContractError, "containers=1"):
                e9._wait_for_modal_container_drain(verify_post_exit=True)

    def test_drain_snapshot_timeouts_are_clamped_to_remaining_deadline(self):
        from unittest.mock import patch

        now = [0.0]
        timeouts = []

        def snapshot(*, timeout_seconds):
            timeouts.append(timeout_seconds)
            now[0] += timeout_seconds
            return [{"container_id": "active-container"}], [], {}

        def sleep(seconds):
            now[0] += seconds

        with patch.object(e9.time, "monotonic", side_effect=lambda: now[0]), patch.object(
            e9.time, "sleep", side_effect=sleep
        ), patch.object(e9, "_modal_drain_inventory_snapshot", side_effect=snapshot) as inventory:
            with self.assertRaisesRegex(e9.DataContractError, "completed after its deadline"):
                e9._wait_for_modal_container_drain(poll_seconds=50.0)

        self.assertEqual(inventory.call_count, 2)
        self.assertEqual(timeouts, [30.0, 10.0])
        self.assertLessEqual(now[0], 90.0)

    def test_modal_run_caller_ephemeral_app_is_recorded_pending_cli_exit(self):
        from unittest.mock import patch

        with patch.object(e9, "_modal_container_inventory", return_value=[]), patch.object(
            e9, "_modal_app_inventory", return_value=[{"app_name": e9.APP_NAME, "state": "ephemeral"}]
        ):
            result = e9._wait_for_modal_container_drain()
        self.assertEqual(result["status"], "DRAINED_PENDING_CLI_EXIT")
        self.assertEqual(result["ephemeral_caller_apps_pending_cli_exit"], 1)

    def test_baseline_replay_failure_skips_wave2_candidate_inventory(self):
        from unittest.mock import patch

        with patch.object(e9, "_authenticated_dev_truth", return_value=synthetic_dev()), patch.object(
            e9, "_load_roster", return_value=({}, None, ["synthetic missing comparator"])
        ) as load_roster:
            result = e9._inventory_and_replay(volume_root=Path("/vol"))
        self.assertEqual(load_roster.call_count, 1)
        self.assertEqual(result["baseline_replay"]["status"], "INCOMPLETE")
        for run_id in e9.WAVE2_RUN_IDS:
            self.assertEqual(result["_roster"][run_id]["status"], "SKIPPED_BASELINE_GATE")

    def test_each_outer_fold_has_a_last_written_immutable_manifest(self):
        truth = synthetic_dev()
        probabilities = np.full((len(truth), len(CANONICAL_LABELS)), 1.0 / len(CANONICAL_LABELS))
        payloads = e9._fold_output_payloads(
            truth,
            {"M0": probabilities},
            families=["G1_lexical"],
            roster={},
            fold_states={},
            attempt_id="synthetic-attempt",
        )
        for fold in range(5):
            prefix = f"outer_{fold}/"
            manifest_path = f"{prefix}artifact_manifest.json"
            keys = list(payloads)
            fold_keys = [key for key in keys if key.startswith(prefix)]
            self.assertEqual(fold_keys[-1], manifest_path)
            manifest = json.loads(payloads[manifest_path])
            self.assertEqual(manifest["fold"], fold)
            self.assertEqual(manifest["training_scope"], "LOCAL_RESEARCH_ONLY")
            for relative, record in manifest["files"].items():
                content = payloads[f"{prefix}{relative}"]
                self.assertEqual(record["size_bytes"], len(content))
                self.assertEqual(record["sha256"], e9._sha256_bytes(content))

    def test_upload_manifest_is_offline_and_counts_only_the_exact_explicit_file_set(self):
        manifest = e9.build_upload_manifest(ROOT)
        self.assertFalse(manifest["modal_contacted"])
        self.assertEqual(manifest["mode"], "code_only")
        self.assertLess(manifest["total_transmitted_bytes"], e9.MAX_UPLOAD_BYTES)
        self.assertEqual(len(manifest["files"]), len(e9.MODAL_CODE_FILES))
        self.assertEqual({row["path"] for row in manifest["files"]}, set(e9.MODAL_CODE_FILES))
        self.assertTrue(all(row["transmission"] == "explicit_local_file" for row in manifest["files"]))
        self.assertTrue(all(row["path"].startswith("src/whatsllm/") and row["path"].endswith(".py") for row in manifest["files"]))

    def test_local_runs_fallback_is_rejected(self):
        with self.assertRaises(e9.DataContractError):
            e9._assert_volume_path(Path("/private/tmp/runs/fake/oof.parquet"), under_runs=True)


class E9LineageTests(unittest.TestCase):
    def setUp(self):
        global LINEAGE_ARTIFACT_PATH, LINEAGE_ARTIFACT_SHA256, LINEAGE_MANIFEST_PATH, LINEAGE_MANIFEST_SHA256
        self.previous_volume_root = e9.VOLUME_ROOT
        self.previous_runs_root = e9.VOLUME_RUNS_ROOT
        self.temporary_directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        volume_root = Path(self.temporary_directory.name)
        artifact_path = volume_root / "runs" / "synthetic" / "model.bin"
        artifact_path.parent.mkdir(parents=True)
        artifact_path.write_bytes(b"synthetic pinned model artifact")
        manifest_path = artifact_path.parent / "source_manifest.json"
        manifest_path.write_text(json.dumps({"source": "synthetic"}), encoding="utf-8")
        e9.VOLUME_ROOT = volume_root
        e9.VOLUME_RUNS_ROOT = volume_root / "runs"
        LINEAGE_ARTIFACT_PATH = artifact_path.as_posix()
        LINEAGE_ARTIFACT_SHA256 = e9._sha256_file(artifact_path)
        LINEAGE_MANIFEST_PATH = manifest_path.as_posix()
        LINEAGE_MANIFEST_SHA256 = e9._sha256_file(manifest_path)
        self.dev = synthetic_dev()
        self.prompts = sorted(self.dev["prompt_id"].unique())
        self.member = "E8a"
        self.member_oof = sha("a")

    def tearDown(self):
        global LINEAGE_ARTIFACT_PATH, LINEAGE_ARTIFACT_SHA256, LINEAGE_MANIFEST_PATH, LINEAGE_MANIFEST_SHA256
        e9.VOLUME_ROOT = self.previous_volume_root
        e9.VOLUME_RUNS_ROOT = self.previous_runs_root
        LINEAGE_ARTIFACT_PATH = ""
        LINEAGE_ARTIFACT_SHA256 = ""
        LINEAGE_MANIFEST_PATH = ""
        LINEAGE_MANIFEST_SHA256 = ""
        self.temporary_directory.cleanup()

    def expected_partition(self, outer: int, inner: int):
        fold_by_prompt = self.dev.drop_duplicates("prompt_id").set_index("prompt_id")["r06_dev_fold"].to_dict()
        fit = sorted(prompt for prompt in self.prompts if fold_by_prompt[prompt] not in {outer, inner})
        predicted = sorted(prompt for prompt in self.prompts if fold_by_prompt[prompt] == inner)
        return fit, predicted

    def test_fifty_prompt_nested_lineage_dag_passes_all_twenty_partitions(self):
        self.assertEqual(len(self.prompts), 50)
        for outer in range(5):
            present = []
            for inner in range(5):
                if outer == inner:
                    continue
                fit, predicted = self.expected_partition(outer, inner)
                manifest = lineage_manifest(
                    member=self.member,
                    oof_digest=self.member_oof,
                    outer_fold=outer,
                    inner_fold=inner,
                    fit_prompts=fit,
                    predicted_prompts=predicted,
                )
                check = e9.validate_nested_lineage(
                    manifest,
                    member_run_id=self.member,
                    expected_oof_sha256=self.member_oof,
                    outer_fold=outer,
                    inner_fold=inner,
                    fit_prompt_ids=fit,
                    predicted_prompt_ids=predicted,
                    expected_fit_id_prompt_pairs=id_prompt_pairs(fit),
                    expected_predicted_id_prompt_pairs=id_prompt_pairs(predicted),
                    trusted_id_prompt=trusted_id_prompt(),
                )
                self.assertEqual(check["status"], "VERIFIED")
                present.append((outer, inner))
            e9.validate_nested_partition_coverage(outer, present)

    def test_contaminated_nested_producers_each_fail_closed(self):
        fit, predicted = self.expected_partition(0, 1)
        cases = []

        trained_on_outer_k = list(fit) + ["prompt-00"]
        cases.append(("producer trained on outer k", lineage_manifest(
            member=self.member, oof_digest=self.member_oof, outer_fold=0, inner_fold=1,
            fit_prompts=trained_on_outer_k, predicted_prompts=predicted,
        )))

        contaminated_ancestor = sorted(set(fit) | {"prompt-10"})
        cases.append(("inner j contaminated ancestor scaler", lineage_manifest(
            member=self.member, oof_digest=self.member_oof, outer_fold=0, inner_fold=1,
            fit_prompts=fit, predicted_prompts=predicted, ancestor_fit=contaminated_ancestor,
        )))

        label_free_manifest = lineage_manifest(
            member=self.member, oof_digest=self.member_oof, outer_fold=0, inner_fold=1,
            fit_prompts=fit, predicted_prompts=predicted,
        )
        label_free_ancestor = label_free_manifest["upstream_manifests"][0]
        label_free_ancestor["label_free_shared"] = True
        label_free_ancestor["feature_sha256"] = sha("8")
        label_free_ancestor["fit_prompt_ids"] = list(label_free_ancestor["fit_prompt_ids"]) + ["prompt-00"]
        cases.append(("label-free ancestor widens fit prompts", label_free_manifest))

        cases.append(("sliced global OOF", lineage_manifest(
            member=self.member, oof_digest=self.member_oof, outer_fold=0, inner_fold=1,
            fit_prompts=fit, predicted_prompts=predicted, sliced=True,
        )))

        cases.append(("wrong member digest", lineage_manifest(
            member=self.member, oof_digest=self.member_oof, outer_fold=0, inner_fold=1,
            fit_prompts=fit, predicted_prompts=predicted, wrong_member_digest=sha("b"),
        )))

        for name, manifest in cases:
            with self.subTest(case=name), self.assertRaises(e9.DataContractError):
                e9.validate_nested_lineage(
                    manifest,
                    member_run_id=self.member,
                    expected_oof_sha256=self.member_oof,
                    outer_fold=0,
                    inner_fold=1,
                    fit_prompt_ids=fit,
                    predicted_prompt_ids=predicted,
                    expected_fit_id_prompt_pairs=id_prompt_pairs(fit),
                    expected_predicted_id_prompt_pairs=id_prompt_pairs(predicted),
                    trusted_id_prompt=trusted_id_prompt(),
                )

    def test_label_free_claim_still_requires_recursive_pinned_artifact_and_partition_digests(self):
        fit, predicted = self.expected_partition(0, 1)
        manifest = lineage_manifest(
            member=self.member,
            oof_digest=self.member_oof,
            outer_fold=0,
            inner_fold=1,
            fit_prompts=fit,
            predicted_prompts=predicted,
        )
        ancestor = manifest["upstream_manifests"][0]
        ancestor["label_free_shared"] = True
        ancestor["feature_sha256"] = sha("8")
        ancestor["pinned_artifact_sha256"] = sha("0")
        with self.assertRaises(e9.DataContractError):
            e9.validate_nested_lineage(
                manifest,
                member_run_id=self.member,
                expected_oof_sha256=self.member_oof,
                outer_fold=0,
                inner_fold=1,
                fit_prompt_ids=fit,
                predicted_prompt_ids=predicted,
                expected_fit_id_prompt_pairs=id_prompt_pairs(fit),
                expected_predicted_id_prompt_pairs=id_prompt_pairs(predicted),
                trusted_id_prompt=trusted_id_prompt(),
            )

    def test_upstream_manifest_must_be_json_and_bind_the_ancestor(self):
        fit, predicted = self.expected_partition(0, 1)
        for mismatch in ("parquet_suffix", "wrong_member_json"):
            with self.subTest(mismatch=mismatch):
                manifest = lineage_manifest(
                    member=self.member,
                    oof_digest=self.member_oof,
                    outer_fold=0,
                    inner_fold=1,
                    fit_prompts=fit,
                    predicted_prompts=predicted,
                )
                ancestor = manifest["upstream_manifests"][0]
                source_manifest = Path(ancestor["upstream_manifest_path"])
                if mismatch == "parquet_suffix":
                    forged_manifest = source_manifest.parent / "oof.parquet"
                    forged_manifest.write_bytes(b"PAR1synthetic OOF bytes")
                else:
                    forged_manifest = source_manifest.parent / "wrong-member.json"
                    payload = json.loads(source_manifest.read_text(encoding="utf-8"))
                    payload["member_run_id"] = "different-member"
                    payload["experiment_id"] = "different-member"
                    forged_manifest.write_text(json.dumps(payload), encoding="utf-8")
                ancestor["upstream_manifest_path"] = forged_manifest.as_posix()
                ancestor["upstream_manifest_sha256"] = e9._sha256_file(forged_manifest)
                with self.assertRaises(e9.DataContractError):
                    e9.validate_nested_lineage(
                        manifest,
                        member_run_id=self.member,
                        expected_oof_sha256=self.member_oof,
                        outer_fold=0,
                        inner_fold=1,
                        fit_prompt_ids=fit,
                        predicted_prompt_ids=predicted,
                        expected_fit_id_prompt_pairs=id_prompt_pairs(fit),
                        expected_predicted_id_prompt_pairs=id_prompt_pairs(predicted),
                        trusted_id_prompt=trusted_id_prompt(),
                    )

        valid = lineage_manifest(
            member=self.member,
            oof_digest=self.member_oof,
            outer_fold=0,
            inner_fold=1,
            fit_prompts=fit,
            predicted_prompts=predicted,
        )
        ancestor = valid["upstream_manifests"][0]
        ancestor["upstream_manifest_sha256"] = sha("0")
        with self.assertRaises(e9.DataContractError):
            e9.validate_nested_lineage(
                valid,
                member_run_id=self.member,
                expected_oof_sha256=self.member_oof,
                outer_fold=0,
                inner_fold=1,
                fit_prompt_ids=fit,
                predicted_prompt_ids=predicted,
                expected_fit_id_prompt_pairs=id_prompt_pairs(fit),
                expected_predicted_id_prompt_pairs=id_prompt_pairs(predicted),
                trusted_id_prompt=trusted_id_prompt(),
            )

    def test_wrong_type_lineage_and_relabelled_id_slice_raise_contract_errors(self):
        fit, predicted = self.expected_partition(0, 1)
        malformed = lineage_manifest(member=self.member, oof_digest=self.member_oof, outer_fold=0, inner_fold=1, fit_prompts=fit, predicted_prompts=predicted)
        malformed["outer_fold"] = [0]
        with self.assertRaises(e9.DataContractError):
            e9.validate_nested_lineage(
                malformed,
                member_run_id=self.member,
                expected_oof_sha256=self.member_oof,
                outer_fold=0,
                inner_fold=1,
                fit_prompt_ids=fit,
                predicted_prompt_ids=predicted,
                expected_fit_id_prompt_pairs=id_prompt_pairs(fit),
                expected_predicted_id_prompt_pairs=id_prompt_pairs(predicted),
                trusted_id_prompt=trusted_id_prompt(),
            )

        relabelled = lineage_manifest(member=self.member, oof_digest=self.member_oof, outer_fold=0, inner_fold=1, fit_prompts=fit, predicted_prompts=predicted)
        relabelled_pairs = list(relabelled["predicted_id_prompt_pairs"])
        identifier, _ = relabelled_pairs[0]
        relabelled_pairs[0] = (identifier, "prompt-49")
        relabelled["predicted_id_prompt_pairs"] = relabelled_pairs
        relabelled["predicted_id_prompt_digest"] = e9._canonical_id_prompt_digest(relabelled_pairs)
        with self.assertRaises(e9.DataContractError):
            e9.validate_nested_lineage(
                relabelled,
                member_run_id=self.member,
                expected_oof_sha256=self.member_oof,
                outer_fold=0,
                inner_fold=1,
                fit_prompt_ids=fit,
                predicted_prompt_ids=predicted,
                expected_fit_id_prompt_pairs=id_prompt_pairs(fit),
                expected_predicted_id_prompt_pairs=id_prompt_pairs(predicted),
                trusted_id_prompt=trusted_id_prompt(),
            )

    def test_missing_inner_fold_breaks_coverage(self):
        present = [(0, 2), (0, 3), (0, 4)]
        with self.assertRaises(e9.DataContractError):
            e9.validate_nested_partition_coverage(0, present)

    def test_incomplete_family_is_not_admitted_to_available_subset(self):
        roster = {run_id: {"status": "AVAILABLE"} for run_id in e9.EXPECTED_ROSTER_RUNS}
        family = "G2_modernbert"
        roster[e9.EXPECTED_ROSTER[family][2]] = {"status": "MISSING"}
        complete = e9.complete_family_roster(roster)
        self.assertNotIn(family, complete)
        self.assertIn("G1_lexical", complete)

    def test_available_subset_digest_changes_with_member_oof_digest(self):
        roster = {
            run_id: {"run_id": run_id, "status": "AVAILABLE", "sha256": e9._sha256_bytes(run_id.encode())}
            for run_id in e9.EXPECTED_ROSTER_RUNS
        }
        first = e9._public_roster(roster)["available_complete_family_pool_digest"]
        roster[e9.EXPECTED_ROSTER["G1_lexical"][0]]["sha256"] = "f" * 64
        second = e9._public_roster(roster)["available_complete_family_pool_digest"]
        self.assertNotEqual(first, second)


class E9PoolingAndBootstrapTests(unittest.TestCase):
    def test_m0_matches_hand_normalized_equal_family_geometric_mean(self):
        p1 = np.full((2, 18), 0.01, dtype=np.float64)
        p2 = np.full((2, 18), 0.02, dtype=np.float64)
        p1[0, 0] = 0.83
        p1[1, 1] = 0.83
        p2[0, 1] = 0.66
        p2[1, 0] = 0.66
        groups = np.stack([np.log(e9.normalize_member_probabilities(p1)), np.log(e9.normalize_member_probabilities(p2))])
        actual = e9.m0_equal_family_pool(groups)
        logits = np.mean(groups, axis=0)
        expected = np.exp(logits - logits.max(axis=1, keepdims=True))
        expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(actual, expected, atol=1e-14)
        np.testing.assert_allclose(actual.sum(axis=1), 1.0, atol=1e-12)

    def test_duplicate_prompt_bootstrap_uses_multiplicity_weighted_confusion(self):
        y = np.tile(np.arange(18, dtype=np.int64), 2)
        prompts = np.repeat(["p0", "p1"], 18)
        p = np.zeros((36, 18), dtype=np.float64)
        p[np.arange(36), y] = 1.0
        # Prompt p1 predicts the next class, leaving p0 perfectly correct.
        p[18:, :] = 0.0
        p[18:, (y[18:] + 1) % 18] = 1.0
        weighted = e9.weighted_prompt_cluster_metrics(y, p, prompts, {"p0": 2, "p1": 0})
        duplicated_y = np.concatenate([y[:18], y[:18]])
        duplicated_p = np.concatenate([p[:18], p[:18]])
        explicit = e9.weighted_prompt_cluster_metrics(
            duplicated_y,
            duplicated_p,
            np.repeat("duplicate-p0", 36),
            {"duplicate-p0": 1},
        )
        self.assertEqual(weighted["total_weight"], 36)
        self.assertEqual(weighted["confusion_matrix_18"], explicit["confusion_matrix_18"])
        self.assertEqual(weighted["balanced_accuracy_18"], 1.0)
        self.assertEqual(weighted["macro_f1"], 1.0)

    def test_row_shuffle_does_not_change_aligned_member_probabilities(self):
        truth = synthetic_dev()
        rng = np.random.default_rng(20261207)
        logits = rng.normal(size=(len(truth), 18))
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        order = rng.permutation(len(truth))
        entry_a = {"_frame": truth, "_probabilities": probs}
        entry_b = {"_frame": truth.iloc[order].reset_index(drop=True), "_probabilities": probs[order]}
        np.testing.assert_array_equal(
            e9._aligned_member_probabilities(entry_a, truth),
            e9._aligned_member_probabilities(entry_b, truth),
        )


class E9EstimatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.logs, cls.labels, cls.test_logs, cls.prompts = synthetic_group_logs()

    def test_m1_simplex_and_m2_centered_bias_identities(self):
        probabilities, states = e9.fit_fold_methods(self.logs, [CANONICAL_LABELS[index] for index in self.labels], self.prompts, self.test_logs)
        weights = np.asarray(states["M1"]["weights"], dtype=np.float64)
        bias = np.asarray(states["M2"]["bias"], dtype=np.float64)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=10)
        self.assertTrue(np.all(weights >= 0.0))
        self.assertLessEqual(float(np.dot(weights, weights)), 1.0 / 3.0 + 1e-7)
        self.assertAlmostEqual(float(bias.mean()), 0.0, places=10)
        self.assertAlmostEqual(float(states["M2"]["bias_l2_norm"]), float(np.linalg.norm(bias)), places=10)
        for matrix in probabilities.values():
            self.assertTrue(np.all(np.isfinite(matrix)))
            np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-12)

    def test_m3_numeric_json_state_replays_exactly(self):
        probabilities, states = e9.fit_fold_methods(self.logs, [CANONICAL_LABELS[index] for index in self.labels], self.prompts, self.test_logs)
        serialized = json.dumps(states["M3"], allow_nan=False)
        state = json.loads(serialized)
        replayed = e9.replay_lr_json(self.test_logs, state)
        np.testing.assert_allclose(replayed, probabilities["M3"], atol=1e-12)

    def test_fitted_results_are_invariant_to_inner_row_shuffling(self):
        labels = [CANONICAL_LABELS[index] for index in self.labels]
        expected_probabilities, expected_state = e9.fit_fold_methods(self.logs, labels, self.prompts, self.test_logs)
        order = np.random.default_rng(20261207).permutation(len(labels))
        shuffled_probabilities, shuffled_state = e9.fit_fold_methods(
            self.logs[:, order, :],
            [labels[index] for index in order],
            [self.prompts[index] for index in order],
            self.test_logs,
        )
        self.assertEqual(shuffled_state, expected_state)
        for method in expected_probabilities:
            np.testing.assert_array_equal(shuffled_probabilities[method], expected_probabilities[method])

    def test_outer_label_permutation_cannot_change_fitted_parameters(self):
        self.assertNotIn("outer_labels", inspect.signature(e9.fit_fold_methods).parameters)
        first = e9.fit_m1_parameters(self.logs, [CANONICAL_LABELS[index] for index in self.labels], self.prompts)
        # This permutation represents a changed outer evaluation label array.
        # It is deliberately not passed to any fitter; only X_meta labels are.
        outer_labels_a = np.arange(180)
        outer_labels_b = np.roll(outer_labels_a, 17)
        self.assertFalse(np.array_equal(outer_labels_a, outer_labels_b))
        second = e9.fit_m1_parameters(self.logs, [CANONICAL_LABELS[index] for index in self.labels], self.prompts)
        self.assertEqual(first, second)

    def test_whole_family_ablation_omits_a_complete_family(self):
        truth = synthetic_dev()
        family_logs = {
            "G1_lexical": np.log(np.full((900, 18), 1.0 / 18.0)),
            "G2_modernbert": np.log(np.full((900, 18), 1.0 / 18.0)),
            "G3_deberta": np.log(np.full((900, 18), 1.0 / 18.0)),
        }
        matrix = e9.m0_equal_family_pool(np.stack(list(family_logs.values())))
        draws = e9._prompt_draw_matrix(truth["prompt_id"].tolist(), n_resamples=12, seed=9)
        rows = e9._leave_one_family_m0_rows(truth, family_logs, method_name="M0_available_subset", draw_matrix=draws)
        self.assertEqual({row["omitted_family"] for row in rows}, set(family_logs))
        self.assertEqual(len(rows), len(family_logs) * 3)
        self.assertTrue(all(row["method"] == "M0_available_subset" for row in rows))
        np.testing.assert_allclose(matrix, 1.0 / 18.0, atol=1e-12)


if __name__ == "__main__":
    unittest.main()

