"""Offline synthetic contracts for the R06A Wave-2 E8 fingerprints module."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from whatsllm.experiments.r06a import modal_r06a_wave2_e8_fingerprints as e8


class _Normalizer:
    def __getstate__(self):
        return "identity-normalizer"


class _Backend:
    normalizer = _Normalizer()


class _TinyTokenizer:
    backend_tokenizer = _Backend()

    def __init__(self, *, vocab=None, offset_shift=0):
        self._vocab = vocab or {"a": 0, "b": 1, "c": 2, "x": 3, "y": 4}
        self.offset_shift = offset_shift

    def get_vocab(self):
        return dict(self._vocab)

    def __call__(
        self,
        text,
        *,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=False,
        return_attention_mask=False,
    ):
        ids, offsets = [], []
        for index, char in enumerate(str(text)):
            if char.isspace():
                continue
            ids.append(ord(char) % 97)
            offsets.append((index + self.offset_shift, index + 1 + self.offset_shift))
        result = {"input_ids": ids}
        if return_offsets_mapping:
            result["offset_mapping"] = offsets
        return result


class UploadAndFeatureContracts(unittest.TestCase):
    def test_upload_cap_is_strict_and_counts_every_occurrence(self):
        self.assertEqual(e8.account_upload_bytes([e8.CAP_BYTES - 1]), e8.CAP_BYTES - 1)
        with self.assertRaises(e8.DataContractError):
            e8.account_upload_bytes([e8.CAP_BYTES])
        with self.assertRaises(e8.DataContractError):
            e8.account_upload_bytes([e8.CAP_BYTES + 1])
        with self.assertRaises(e8.DataContractError):
            e8.account_upload_bytes([e8.CAP_BYTES - 2, 1, 1])
        self.assertTrue(e8._has_forbidden_upload_alias("src/whatsllm/lockbox_helper.py"))
        manifest = e8.build_upload_manifest(ROOT)
        self.assertTrue({
            "src/whatsllm/csv_utils.py",
            "src/whatsllm/lockbox.py",
            "src/whatsllm/metrics.py",
            "src/whatsllm/schema.py",
            "src/whatsllm/split.py",
            "src/whatsllm/experiments/r06a/modal_r06a_wave2_e8_fingerprints.py",
        }.issubset(e8.MODAL_CODE_PATHS))
        for relative in (*e8.UPLOAD_DATA_PATHS, "src/whatsllm/schema.py"):
            mounts = {entry.mount for entry in manifest if entry.relative_path == relative}
            self.assertEqual(mounts, {"explicit_cpu_image_file", "explicit_a10_image_file"})
        self.assertEqual(
            e8.account_upload_bytes(entry.size_bytes for entry in manifest),
            sum(entry.size_bytes for entry in manifest),
        )
        self.assertEqual(len(manifest), 2 * (len(e8.UPLOAD_DATA_PATHS) + len(e8.MODAL_CODE_PATHS)))
        self.assertIn("src/whatsllm/lockbox.py", {entry.relative_path for entry in manifest})

    def test_container_root_resolution_and_cpu_rate_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "root"
            marker = project / "research/NTL-R06/artifacts/r06_split_assignments.csv"
            marker.parent.mkdir(parents=True)
            marker.write_text("synthetic split marker\n", encoding="utf-8")
            self.assertEqual(
                e8._resolve_project_root(
                    remote_split_path=marker,
                    container_root=project,
                ),
                project.resolve(),
            )
            self.assertEqual(
                e8._resolve_project_root(
                    source_file=project / "src/whatsllm/experiments/r06a/module.py",
                ),
                project.resolve(),
            )
        previous = os.environ.pop("MODAL_CPU_USD_PER_CORE_HOUR", None)
        try:
            with self.assertRaisesRegex(e8.DataContractError, "set MODAL_CPU_USD_PER_CORE_HOUR"):
                e8._checked_cpu_rate()
            os.environ["MODAL_CPU_USD_PER_CORE_HOUR"] = "not-a-number"
            with self.assertRaisesRegex(e8.DataContractError, "not numeric"):
                e8._checked_cpu_rate()
            os.environ["MODAL_CPU_USD_PER_CORE_HOUR"] = "0.04716"
            self.assertEqual(e8._checked_cpu_rate(), 0.04716)
        finally:
            os.environ.pop("MODAL_CPU_USD_PER_CORE_HOUR", None)
            if previous is not None:
                os.environ["MODAL_CPU_USD_PER_CORE_HOUR"] = previous

    def test_fresh_ledger_deduplicates_jobs_runs_and_enforces_credit_gate(self):
        now = datetime.now(timezone.utc)
        record = {
            "job_id": "wave2-job-1",
            "app_name": e8.APP_NAME,
            "wave2_track": "E8",
            "formula_cost_usd": 0.10,
            "cpu_core_seconds": 100.0,
            "a10_seconds": 50.0,
            "start_time_iso": now.isoformat(),
            "end_time_iso": now.isoformat(),
        }
        ledger = {
            "profiles": {"modal_new_01": {
                "status": "ACTIVE",
                "real_ui_observed_at_iso": now.isoformat(),
                "real_ui_spent_usd": 13.85,
                "real_ui_remaining_credit_usd": 16.15,
                "wave2_formula_budget_cap_usd": 10.50,
                "wave2_real_spend_soft_stop_usd": 27.50,
            }},
            "jobs": [record],
            "runs": [record],
        }
        state = e8.modal_ledger_state(ledger, now=now)
        self.assertEqual(state["wave2_formula_so_far_usd"], 0.10)
        self.assertEqual(state["e8_formula_spent_usd"], 0.10)
        self.assertEqual(state["e8_cpu_core_seconds"], 100.0)
        self.assertEqual(state["e8_a10_seconds"], 50.0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / e8.MODAL_LEDGER_RELATIVE
            ledger_path.parent.mkdir(parents=True)
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            admitted = e8.enforce_modal_dispatch_gate(
                planned_usd=e8.TOTAL_COST_CAP_USD - 0.10,
                cpu_rate_usd_per_core_hour=0.04716,
                projected_cpu_core_seconds=100.0,
                projected_a10_seconds=50.0,
                peak_reserved_gib=20.0,
                project_root=root,
                now=now,
            )
            self.assertEqual(admitted["e8_rows"], 1)
            stale = json.loads(json.dumps(ledger))
            stale["profiles"]["modal_new_01"]["real_ui_observed_at_iso"] = (
                now - timedelta(seconds=e8.BALANCE_SNAPSHOT_MAX_AGE_SECONDS + 1)
            ).isoformat()
            ledger_path.write_text(json.dumps(stale), encoding="utf-8")
            with self.assertRaisesRegex(e8.DataContractError, "stale"):
                e8.enforce_modal_dispatch_gate(
                    planned_usd=e8.TOTAL_COST_CAP_USD - 0.10,
                    cpu_rate_usd_per_core_hour=0.04716,
                    projected_cpu_core_seconds=0,
                    projected_a10_seconds=0,
                    peak_reserved_gib=0,
                    project_root=root,
                    now=now,
                )
            boundary = json.loads(json.dumps(ledger))
            boundary["profiles"]["modal_new_01"]["real_ui_spent_usd"] = 26.60
            ledger_path.write_text(json.dumps(boundary), encoding="utf-8")
            with self.assertRaisesRegex(e8.TimingBudgetExceeded, "soft stop"):
                e8.enforce_modal_dispatch_gate(
                    planned_usd=e8.TOTAL_COST_CAP_USD - 0.10,
                    cpu_rate_usd_per_core_hour=0.04716,
                    projected_cpu_core_seconds=0,
                    projected_a10_seconds=0,
                    peak_reserved_gib=0,
                    project_root=root,
                    now=now,
                )
            threshold = json.loads(json.dumps(ledger))
            threshold["profiles"]["modal_new_01"]["real_ui_spent_usd"] = (
                27.50 - 1.25 * (e8.TOTAL_COST_CAP_USD - 0.10)
            )
            ledger_path.write_text(json.dumps(threshold), encoding="utf-8")
            with self.assertRaisesRegex(e8.TimingBudgetExceeded, "soft stop"):
                e8.enforce_modal_dispatch_gate(
                    planned_usd=e8.TOTAL_COST_CAP_USD - 0.10,
                    cpu_rate_usd_per_core_hour=0.04716,
                    projected_cpu_core_seconds=0,
                    projected_a10_seconds=0,
                    peak_reserved_gib=0,
                    project_root=root,
                    now=now,
                )
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            with self.assertRaisesRegex(e8.TimingBudgetExceeded, "CPU projection"):
                e8.enforce_modal_dispatch_gate(
                    planned_usd=e8.TOTAL_COST_CAP_USD - 0.10,
                    cpu_rate_usd_per_core_hour=0.04716,
                    projected_cpu_core_seconds=(e8.CPU_COST_CAP_USD / 0.04716 * 3600.0 * 1.000001),
                    projected_a10_seconds=0,
                    peak_reserved_gib=0,
                    project_root=root,
                    now=now,
                )
            with self.assertRaisesRegex(e8.TimingBudgetExceeded, "A10 projection"):
                e8.enforce_modal_dispatch_gate(
                    planned_usd=e8.TOTAL_COST_CAP_USD - 0.10,
                    cpu_rate_usd_per_core_hour=0.04716,
                    projected_cpu_core_seconds=0,
                    projected_a10_seconds=e8.A10_SECONDS_CAP,
                    peak_reserved_gib=0,
                    project_root=root,
                    now=now,
                )

    def test_dispatch_gate_enforces_cumulative_e8_formula_cost_cap(self):
        now = datetime.now(timezone.utc)

        def write_ledger(root, *, e8_formula_spend):
            records = []
            if e8_formula_spend:
                records.append({
                    "job_id": "e8-recorded-spend",
                    "app_name": e8.APP_NAME,
                    "wave2_track": "E8",
                    "formula_cost_usd": e8_formula_spend,
                    "start_time_iso": now.isoformat(),
                    "end_time_iso": now.isoformat(),
                })
            ledger = {
                "profiles": {"modal_new_01": {
                    "status": "ACTIVE",
                    "real_ui_observed_at_iso": now.isoformat(),
                    "real_ui_spent_usd": 13.85,
                    "real_ui_remaining_credit_usd": 16.15,
                    "wave2_formula_budget_cap_usd": 10.50,
                    "wave2_real_spend_soft_stop_usd": 27.50,
                }},
                "jobs": records,
                "runs": [],
            }
            ledger_path = root / e8.MODAL_LEDGER_RELATIVE
            ledger_path.parent.mkdir(parents=True, exist_ok=True)
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            common = {
                "cpu_rate_usd_per_core_hour": 0.04716,
                "projected_cpu_core_seconds": 0.0,
                "projected_a10_seconds": 0.0,
                "peak_reserved_gib": 0.0,
                "project_root": root,
                "now": now,
            }
            write_ledger(root, e8_formula_spend=0.0)
            for planned in (e8.TOTAL_COST_CAP_USD, e8.TOTAL_COST_CAP_USD - 0.01):
                with self.subTest(planned=planned):
                    e8.enforce_modal_dispatch_gate(planned_usd=planned, **common)
            with self.assertRaisesRegex(e8.TimingBudgetExceeded, r"cumulative E8 formula spend exceeds \$0\.90"):
                e8.enforce_modal_dispatch_gate(planned_usd=0.91, **common)

            write_ledger(root, e8_formula_spend=e8.TOTAL_COST_CAP_USD)
            e8.enforce_modal_dispatch_gate(planned_usd=0.0, **common)
            write_ledger(root, e8_formula_spend=0.91)
            with self.assertRaisesRegex(e8.TimingBudgetExceeded, r"cumulative E8 formula spend exceeds \$0\.90"):
                e8.enforce_modal_dispatch_gate(planned_usd=0.0, **common)

    def test_each_remote_result_and_failure_is_recorded(self):
        now = datetime.now(timezone.utc)
        ledger = {
            "profiles": {"modal_new_01": {
                "status": "ACTIVE",
                "real_ui_observed_at_iso": now.isoformat(),
                "real_ui_spent_usd": 13.85,
                "real_ui_remaining_credit_usd": 16.15,
                "wave2_formula_budget_cap_usd": 10.50,
                "wave2_real_spend_soft_stop_usd": 27.50,
            }},
            "jobs": [],
            "runs": [],
        }
        class Remote:
            def __init__(self, *, fail=False, invalid=False):
                self.fail = fail
                self.invalid = invalid

            def remote(self):
                if self.fail:
                    raise RuntimeError("synthetic remote failure")
                if self.invalid:
                    return {"cpu_wall_seconds": float("nan"), "cpu_core_seconds": 1.0}
                return {"cpu_wall_seconds": 2.0, "cpu_core_seconds": 4.0}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / e8.MODAL_LEDGER_RELATIVE
            ledger_path.parent.mkdir(parents=True)
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            completed = e8._invoke_modal_checked(
                Remote(),
                job_name="synthetic_completed",
                resource="cpu",
                cpu_rate_usd_per_core_hour=0.04716,
                planned_usd=0.0,
                projected_cpu_core_seconds=4,
                projected_a10_seconds=0,
                project_root=root,
            )
            self.assertEqual(completed["cpu_core_seconds"], 4.0)
            with self.assertRaisesRegex(RuntimeError, "synthetic remote failure"):
                e8._invoke_modal_checked(
                    Remote(fail=True),
                    job_name="synthetic_failed",
                    resource="cpu",
                    cpu_rate_usd_per_core_hour=0.04716,
                    planned_usd=0.0,
                    projected_cpu_core_seconds=0,
                    projected_a10_seconds=0,
                    project_root=root,
                )
            with self.assertRaisesRegex(e8.DataContractError, "non-finite"):
                e8._invoke_modal_checked(
                    Remote(invalid=True),
                    job_name="synthetic_invalid_measurement",
                    resource="cpu",
                    cpu_rate_usd_per_core_hour=0.04716,
                    planned_usd=0.0,
                    projected_cpu_core_seconds=0,
                    projected_a10_seconds=0,
                    project_root=root,
                )
            saved = json.loads(ledger_path.read_text(encoding="utf-8"))
            rows = [row for row in saved["jobs"] if row.get("wave2_track") == "E8"]
            self.assertEqual([row["status"] for row in rows], ["COMPLETED", "FAILED", "FAILED"])
            self.assertTrue(all(row["wall_seconds"] >= 0 for row in rows))

    def test_post_observation_spend_is_deducted_and_nonfinite_guards_fail_closed(self):
        now = datetime.now(timezone.utc)
        observed = now - timedelta(seconds=60)
        spent_after_observation = {
            "job_id": "wave2-late-job",
            "app_name": "some-wave2-app",
            "wave2_track": "E7",
            "formula_cost_usd": 0.20,
            "end_time_iso": (now - timedelta(seconds=30)).isoformat(),
        }
        ledger = {
            "profiles": {"modal_new_01": {
                "status": "ACTIVE",
                "real_ui_observed_at_iso": observed.isoformat(),
                "real_ui_spent_usd": 13.85,
                "real_ui_remaining_credit_usd": 16.15,
                "wave2_formula_budget_cap_usd": 10.50,
                "wave2_real_spend_soft_stop_usd": 27.50,
            }},
            "jobs": [spent_after_observation],
            "runs": [],
        }
        state = e8.modal_ledger_state(ledger, now=now)
        self.assertAlmostEqual(state["post_observation_wave2_formula_spend_usd"], 0.20)
        self.assertAlmostEqual(state["post_observation_real_spend_usd"], 0.2875)
        self.assertAlmostEqual(state["estimated_remaining_credit_after_ledger_usd"], 15.8625)
        self.assertAlmostEqual(state["estimated_real_spent_after_ledger_usd"], 14.1375)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / e8.MODAL_LEDGER_RELATIVE
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(ledger), encoding="utf-8")
            admitted = e8.enforce_modal_dispatch_gate(
                planned_usd=0.5,
                cpu_rate_usd_per_core_hour=0.04716,
                projected_cpu_core_seconds=0,
                projected_a10_seconds=0,
                peak_reserved_gib=0,
                project_root=root,
                now=now,
            )
            self.assertAlmostEqual(admitted["projected_real_spend_usd"], 14.7625)
            self.assertAlmostEqual(admitted["projected_remaining_credit_usd"], 15.2375)
            for field, invalid in (("real_ui_spent_usd", float("nan")), ("real_ui_remaining_credit_usd", float("inf")), ("wave2_formula_budget_cap_usd", float("nan"))):
                corrupted = json.loads(json.dumps(ledger))
                corrupted["profiles"]["modal_new_01"][field] = invalid
                path.write_text(json.dumps(corrupted, allow_nan=True), encoding="utf-8")
                with self.subTest(field=field), self.assertRaises(e8.DataContractError):
                    e8.modal_ledger_state(corrupted, now=now)
            path.write_text(json.dumps(ledger), encoding="utf-8")
            for kwargs in (
                {"planned_usd": float("nan")},
                {"cpu_rate_usd_per_core_hour": float("inf")},
                {"projected_a10_seconds": float("nan")},
            ):
                args = {
                    "planned_usd": 0.0,
                    "cpu_rate_usd_per_core_hour": 0.04716,
                    "projected_cpu_core_seconds": 0.0,
                    "projected_a10_seconds": 0.0,
                    "peak_reserved_gib": 0.0,
                    "project_root": root,
                    "now": now,
                }
                args.update(kwargs)
                with self.subTest(kwargs=kwargs), self.assertRaises(e8.DataContractError):
                    e8.enforce_modal_dispatch_gate(**args)

    def test_cross_track_jobs_and_runs_use_the_same_reserve_inclusive_deduction(self):
        now = datetime.now(timezone.utc)
        observed = now - timedelta(minutes=1)
        profile = {
            "status": "ACTIVE",
            "real_ui_observed_at_iso": observed.isoformat(),
            "real_ui_spent_usd": 13.85,
            "real_ui_remaining_credit_usd": 16.15,
        }
        for track in ("E6", "E7", "E8", "E9"):
            for collection_name in ("jobs", "runs"):
                record = {
                    "job_id": f"{track}-synthetic-job",
                    "wave2_track": track,
                    "formula_cost_usd": 0.20,
                    "estimated_cost_with_15_percent_reserve_usd": 0.25,
                    "end_time_utc": now.isoformat(),
                }
                ledger = {
                    "profiles": {"modal_new_01": profile},
                    "jobs": [record] if collection_name == "jobs" else [],
                    "runs": [record] if collection_name == "runs" else [],
                }
                with self.subTest(track=track, collection=collection_name):
                    state = e8.modal_ledger_state(ledger, now=now)
                    self.assertAlmostEqual(state["post_observation_real_spend_usd"], 0.25 * 1.25)
                    self.assertAlmostEqual(
                        state["estimated_remaining_credit_after_ledger_usd"],
                        16.15 - 0.25 * 1.25,
                    )

        duplicate = {
            "job_id": "same-job",
            "wave2_track": "E8",
            "formula_cost_usd": 0.20,
            "estimated_cost_with_15_percent_reserve_usd": 0.25,
            "end_time_utc": now.isoformat(),
        }
        duplicate_later = dict(duplicate, end_time_utc=(now + timedelta(seconds=1)).isoformat())
        deduplicated = e8.modal_ledger_state({
            "profiles": {"modal_new_01": profile},
            "jobs": [duplicate, duplicate_later],
            "runs": [dict(duplicate)],
        }, now=now)
        self.assertAlmostEqual(deduplicated["post_observation_real_spend_usd"], 0.625)
        self.assertEqual(len(e8._all_ledger_cost_rows({"jobs": [duplicate], "runs": [dict(duplicate)]})), 1)

    def test_wave1_schema_adapters_normalize_historical_oofs(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = []
        for prompt_index in range(50):
            fold = prompt_index // 10
            for label_index, label in enumerate(e8.CANONICAL_LABELS):
                rows.append({
                    "id": f"id-{prompt_index:02d}-{label_index:02d}",
                    "prompt_id": f"prompt-{prompt_index:02d}",
                    "model": label,
                    "fold": fold,
                    "dev_fold": fold,
                    "r06_dev_fold": fold,
                    "pred_model": label,
                    **{f"prob_{candidate}": float(candidate_index == label_index)
                       for candidate_index, candidate in enumerate(e8.CANONICAL_LABELS)},
                    **{f"prob_{candidate_index:02d}": float(candidate_index == label_index)
                       for candidate_index in range(len(e8.CANONICAL_LABELS))},
                })
        raw_meta = {
            "training_scope": e8.TRAINING_SCOPE,
            "competition_submission_scope_status": e8.SUBMISSION_SCOPE,
            "r06_split_sha256": e8.EXPECTED_SPLIT_SHA256,
        }
        cases = (
            (
                {"fold": "fold", "probabilities": "indexed", "prediction": "pred_model"},
                "fold", False, False, raw_meta,
            ),
            (
                {"fold": "dev_fold", "probabilities": "named", "prediction": None},
                "dev_fold", True, False, raw_meta,
            ),
            (
                {"fold": "dev_fold", "probabilities": "named", "prediction": "pred_model", "json_quoted_metadata": True},
                "dev_fold", False, True, {key: json.dumps(value) for key, value in raw_meta.items()},
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.parquet"
            for index, (adapter_base, fold_column, omit_prediction, json_meta, metadata_values) in enumerate(cases):
                frame = pd.DataFrame(rows)
                if omit_prediction:
                    frame = frame.drop(columns=["pred_model"])
                table = pa.Table.from_pandas(frame, preserve_index=False)
                metadata = {key.encode(): value.encode() for key, value in metadata_values.items()}
                pq.write_table(table.replace_schema_metadata(metadata), path)
                digest = e8._sha256_file(path)
                adapter = {**adapter_base, "sha256": digest}
                if json_meta:
                    adapter["json_quoted_metadata"] = True
                with mock.patch.dict(e8.WAVE1_OOF_ADAPTERS, {f"synthetic_{index}": adapter}):
                    adapted, verified_digest, _ = e8._read_wave1_comparison_oof(
                        path,
                        run_id=f"synthetic_{index}",
                        expected_sha256=digest,
                    )
                    self.assertEqual(verified_digest, digest)
                    self.assertEqual(adapted["r06_dev_fold"].tolist(), frame[fold_column].tolist())
                    self.assertEqual(adapted["pred_model"].tolist(), adapted["model"].tolist())
                    self.assertEqual(adapted.iloc[0][f"prob_{e8.CANONICAL_LABELS[0]}"], 1.0)
                    with self.assertRaisesRegex(e8.DataContractError, "pinned digest"):
                        e8._read_wave1_comparison_oof(
                            path,
                            run_id=f"synthetic_{index}",
                            expected_sha256="0" * 64,
                        )

    def test_a10_worker_budget_checks_remaining_time_and_commit_reserve(self):
        self.assertEqual(e8.enforce_a10_worker_budget(80, 100, commit_reserve_seconds=20), 100)
        with self.assertRaises(e8.TimingBudgetExceeded):
            e8.enforce_a10_worker_budget(81, 100, commit_reserve_seconds=20)
        for value in (float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(e8.DataContractError):
                e8.enforce_a10_worker_budget(1, value)

    def test_modal_drain_runs_in_finally_on_success_and_failure(self):
        with mock.patch.object(e8, "_run_modal_wave2_e8_body", return_value={"status": "ok"}), \
             mock.patch.object(e8, "wait_for_modal_container_drain", return_value={"status": "DRAINED"}) as drain:
            result = e8._run_modal_wave2_e8()
        self.assertEqual(result["container_drain"]["status"], "DRAINED")
        drain.assert_called_once()

    def test_reuse_cached_a10_mode_runs_all_cpu_outputs_without_gpu_dispatch(self):
        cpu_rate = 0.04716
        state = {
            "e8_cpu_core_seconds": 2725.8,
            "e8_a10_seconds": 1675.0,
            "e8_formula_spent_usd": 0.4963,
        }
        calls = []
        gate_calls = []

        def check_gate(**kwargs):
            gate_calls.append(dict(kwargs))
            self.assertEqual(kwargs["projected_a10_seconds"], 0.0)
            projected_cpu_cost = e8.cpu_cost_usd(
                state["e8_cpu_core_seconds"] + kwargs["projected_cpu_core_seconds"],
                cpu_rate_usd_per_core_hour=cpu_rate,
            )
            self.assertLessEqual(projected_cpu_cost, e8.CPU_COST_CAP_USD + 1e-9)
            self.assertLessEqual(
                state["e8_formula_spent_usd"] + kwargs["planned_usd"],
                e8.TOTAL_COST_CAP_USD + 1e-9,
            )
            total_projection = (
                state["e8_formula_spent_usd"]
                + e8.cpu_cost_usd(
                    kwargs["projected_cpu_core_seconds"],
                    cpu_rate_usd_per_core_hour=cpu_rate,
                )
                + kwargs["projected_a10_seconds"] / 3600.0 * e8.A10_USD_PER_HOUR
            )
            self.assertLessEqual(total_projection, e8.TOTAL_COST_CAP_USD + 1e-9)
            return {"status": "ADMITTED"}

        def result_for(job_name, args):
            if job_name == "ensure_e8_snapshots":
                return {"tokenizer_manifest_sha256": "d" * 64, "cpu_core_seconds": 10.0}
            if job_name == "build_e8a_feature_cache":
                return {
                    "status": "VERIFIED_CACHE_REUSED", "feature_config_digest": "e8a-feature",
                    "rows": 4133, "cpu_core_seconds": 10.0,
                }
            if job_name.startswith("e8a_outer_fold_"):
                fold = int(job_name.rsplit("_", 1)[1])
                return {
                    "fold": fold, "config_digest": "e8a-config", "experiment_id": "E8a_B04_lexical_stylometry_fertility",
                    "cpu_core_seconds": 2312.1,
                    "artifact_path": f"/vol/runs/NTL-R06A/W2/e8a/{fold}",
                    "artifact_manifest_sha256": "a" * 64,
                }
            if job_name == "audit_e8b_alignment":
                return {
                    "status": "VERIFIED_CACHE_REUSED", "rows": 4133,
                    "feature_config_digest": "alignment-config", "cpu_core_seconds": 10.0,
                }
            if job_name == "build_e8b_feature_cache":
                return {
                    "status": "VERIFIED_CACHE_REUSED", "feature_config_digest": "e8b-feature",
                    "rows": 4133, "cpu_core_seconds": 10.0,
                }
            if job_name.startswith("e8b_outer_fold_"):
                fold = int(job_name.rsplit("_", 1)[1])
                return {
                    "fold": fold, "cpu_core_seconds": 104.0,
                    "paired": {"fold": fold, "config_digest": "e8b-config", "cpu_core_seconds": 52.0},
                    "single_scale_control": {
                        "fold": fold, "config_digest": "single-config", "cpu_core_seconds": 52.0,
                    },
                }
            if job_name.startswith("aggregate_"):
                return {
                    "experiment_id": args[0], "config_digest": args[1],
                    "cpu_core_seconds": 10.0, "base_path": "/vol/runs/NTL-R06A/W2/aggregate",
                    "manifest_sha256": "b" * 64,
                }
            if job_name == "finalize_e8_registered_comparisons":
                return {"status": "COMPARISONS_REGISTERED", "cpu_core_seconds": 10.0}
            raise AssertionError(f"unexpected E8 dispatch: {job_name}")

        def invoke(_remote_function, *args, **kwargs):
            job_name = kwargs["job_name"]
            resource = kwargs["resource"]
            projection = kwargs["projected_a10_seconds"]
            check_gate(
                planned_usd=kwargs["planned_usd"],
                cpu_rate_usd_per_core_hour=kwargs["cpu_rate_usd_per_core_hour"],
                projected_cpu_core_seconds=kwargs["projected_cpu_core_seconds"],
                projected_a10_seconds=projection,
                peak_reserved_gib=kwargs["peak_reserved_gib"],
            )
            remote_kwargs = {
                key: value for key, value in kwargs.items()
                if key not in {
                    "job_name", "resource", "projected_a10_seconds", "projected_cpu_core_seconds",
                    "planned_usd", "cpu_rate_usd_per_core_hour", "peak_reserved_gib",
                }
            }
            calls.append({
                "job_name": job_name, "resource": resource,
                "projected_a10_seconds": projection, "remote_kwargs": remote_kwargs,
                "args": args,
            })
            result = result_for(job_name, args)
            cpu_seconds = float(result.get("cpu_core_seconds", 0.0))
            a10_seconds = float(result.get("gpu_invocation_wall_seconds", 0.0)) if resource == "a10" else 0.0
            state["e8_cpu_core_seconds"] += cpu_seconds
            state["e8_a10_seconds"] += a10_seconds
            state["e8_formula_spent_usd"] += (
                e8.cpu_cost_usd(cpu_seconds, cpu_rate_usd_per_core_hour=cpu_rate)
                + a10_seconds / 3600.0 * e8.A10_USD_PER_HOUR
            )
            return result

        with mock.patch.object(e8, "_checked_cpu_rate", return_value=cpu_rate), \
             mock.patch.object(e8, "_read_current_e8_ledger_state", side_effect=lambda: dict(state)), \
             mock.patch.object(e8, "_invoke_modal_checked", side_effect=invoke), \
             mock.patch.object(e8, "enforce_modal_dispatch_gate", side_effect=check_gate), \
             mock.patch.object(e8, "pull_e8_precomparison_artifacts", return_value={"status": "VERIFIED"}), \
             mock.patch.object(e8, "pull_e8_artifacts_to_local", return_value={"status": "PULLED"}), \
             mock.patch.object(e8, "MODEL_VOLUME", object()), \
             mock.patch.object(e8, "wait_for_modal_container_drain", return_value={"status": "DRAINED"}):
            result = e8._run_modal_wave2_e8(reuse_cached_a10_features=True)

        self.assertEqual(result["status"], "COMPLETED_LOCAL_RESEARCH_ONLY")
        self.assertTrue(result["reused_cached_a10_features"])
        self.assertEqual(result["container_drain"]["status"], "DRAINED")
        self.assertEqual(len(result["outer_folds"]["e8a"]), 5)
        self.assertEqual(len(result["outer_folds"]["e8b"]), 5)
        self.assertEqual(len(result["outer_folds"]["single_scale_control"]), 5)
        self.assertEqual(len(result["aggregates"]), 3)
        self.assertEqual(result["registered_comparisons"]["status"], "COMPARISONS_REGISTERED")
        self.assertEqual(result["e8a_feature_cache"]["status"], "VERIFIED_CACHE_REUSED")
        self.assertEqual(result["e8b_tokenizer_alignment"]["status"], "VERIFIED_CACHE_REUSED")
        self.assertEqual(result["e8b_feature_cache"]["status"], "VERIFIED_CACHE_REUSED")
        self.assertEqual(result["a10_summary"]["full_pass_results"], [])
        self.assertEqual(result["a10_summary"]["preflight_results"], [])
        self.assertEqual(result["a10_summary"]["projected_a10_seconds"], 0.0)
        self.assertEqual(result["a10_summary"]["peak_reserved_gib"], 0.0)
        self.assertEqual(result["a10_seconds_including_probes_load_pass_and_commit"], 1675.0)
        self.assertLessEqual(result["actual_cpu_cost_usd"], e8.CPU_COST_CAP_USD)
        total_raw_cost = (
            result["actual_cpu_cost_usd"]
            + result["a10_seconds_including_probes_load_pass_and_commit"] / 3600.0 * e8.A10_USD_PER_HOUR
        )
        self.assertLessEqual(total_raw_cost, e8.TOTAL_COST_CAP_USD)
        names = [item["job_name"] for item in calls]
        self.assertEqual(sum(name.startswith("e8a_outer_fold_") for name in names), 5)
        self.assertEqual(sum(name.startswith("e8b_outer_fold_") for name in names), 5)
        self.assertEqual(sum(name.startswith("aggregate_") for name in names), 3)
        self.assertFalse(any(name.startswith("preflight_") or name.startswith("extract_") for name in names))
        self.assertTrue(all(item["resource"] == "cpu" for item in calls))
        self.assertTrue(all(item["projected_a10_seconds"] == 0.0 for item in calls))
        self.assertTrue(all(item["projected_a10_seconds"] == 0.0 for item in gate_calls))
        for job_name in ("build_e8a_feature_cache", "audit_e8b_alignment", "build_e8b_feature_cache"):
            call = next(item for item in calls if item["job_name"] == job_name)
            self.assertTrue(call["remote_kwargs"]["reuse_cached_a10_features"])
        finalizer_call = next(item for item in calls if item["job_name"] == "finalize_e8_registered_comparisons")
        self.assertTrue(finalizer_call["args"][2]["a10_summary"]["reused_cached_a10_features"])

    def test_reuse_body_fails_closed_when_cached_e8b_feature_builder_rejects_manifest(self):
        state = {
            "e8_cpu_core_seconds": 2725.8,
            "e8_a10_seconds": 1675.0,
            "e8_formula_spent_usd": 0.4963,
        }
        calls = []

        def invoke(_remote_function, *args, **kwargs):
            job_name = kwargs["job_name"]
            calls.append(job_name)
            if job_name == "ensure_e8_snapshots":
                return {"tokenizer_manifest_sha256": "d" * 64}
            if job_name == "build_e8a_feature_cache":
                return {"feature_config_digest": "e8a-feature", "status": "VERIFIED_CACHE_REUSED"}
            if job_name == "e8a_outer_fold_0":
                return {"cpu_core_seconds": 2312.1, "config_digest": "e8a-config"}
            if job_name == "audit_e8b_alignment":
                return {"status": "VERIFIED_CACHE_REUSED"}
            if job_name == "build_e8b_feature_cache":
                raise e8.DataContractError("artifact manifest is missing or malformed")
            raise AssertionError(f"unexpected E8 dispatch before cache rejection: {job_name}")

        with mock.patch.object(e8, "_checked_cpu_rate", return_value=0.04716), \
             mock.patch.object(e8, "_read_current_e8_ledger_state", side_effect=lambda: dict(state)), \
             mock.patch.object(e8, "_invoke_modal_checked", side_effect=invoke):
            with self.assertRaisesRegex(e8.DataContractError, "artifact manifest"):
                e8._run_modal_wave2_e8_body(reuse_cached_a10_features=True)
        self.assertEqual(calls[-1], "build_e8b_feature_cache")
        self.assertFalse(any(name.startswith("preflight_") or name.startswith("extract_") for name in calls))

    def test_alignment_reuse_digest_matches_immutable_manifest(self):
        rows = pd.DataFrame({
            "id": [f"alignment-{index:04d}" for index in range(4133)],
            "prompt_id": [f"prompt-{index:04d}" for index in range(4133)],
            "text": ["x"] * 4133,
            "model": ["model"] * 4133,
            "r06_dev_fold": [index % 5 for index in range(4133)],
        })
        empty = rows.iloc[0:0].copy()
        snapshots = {
            e8.QWEN_8B["repo_id"]: {"local_path": "/synthetic/qwen8", "resolved_commit_sha": "8" * 40},
            e8.QWEN_17B["repo_id"]: {"local_path": "/synthetic/qwen17", "resolved_commit_sha": "1" * 40},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with mock.patch.object(e8, "load_r06a_inputs", return_value=(rows, empty, {"inputs": "f" * 64})), \
                 mock.patch.object(e8, "_find_verified_snapshot", side_effect=lambda repo: snapshots[repo]), \
                 mock.patch.object(e8, "_qwen_tokenizer", return_value=_TinyTokenizer()):
                first = e8._audit_e8b_alignment_remote(volume_root=root)
                reused = e8._audit_e8b_alignment_remote(
                    reuse_cached_a10_features=True,
                    volume_root=root,
                )
            manifest = e8.verify_immutable_artifacts(e8._alignment_cache_path(root))
        # The persisted digest is over the deterministic alignment report (status ALIGNED).
        report = {
            "status": "ALIGNED",
            "rows": 4133,
            "normalizer_sha256": e8._normalizer_vocab_signature(_TinyTokenizer())[0],
            "vocab_id_map_sha256": e8._normalizer_vocab_signature(_TinyTokenizer())[1],
            "model_revisions": {"qwen3_8b": "8" * 40, "qwen3_1p7b": "1" * 40},
            "input_digests": {"inputs": "f" * 64},
            "window_policy": {"max_positions": e8.WINDOW_POSITIONS, "stride": e8.WINDOW_STRIDE},
        }
        expected_digest = e8._sha256_bytes(e8._canonical_json(report))
        self.assertEqual(first["feature_config_digest"], expected_digest)
        self.assertEqual(reused["status"], "VERIFIED_CACHE_REUSED")
        self.assertEqual(reused["feature_config_digest"], expected_digest)
        self.assertEqual(manifest["feature_config_digest"], expected_digest)

    def test_e8b_reuse_fails_closed_on_missing_or_sha_tampered_volume_artifacts(self):
        identifiers = [f"score-{index:04d}" for index in range(4133)]
        alignment_frame = pd.DataFrame({
            "id": identifiers,
            "text_sha256": ["a" * 64] * len(identifiers),
            "token_sha256": ["b" * 64] * len(identifiers),
            "token_count": np.ones(len(identifiers), dtype=np.int64),
        })
        score_frame = pd.DataFrame({
            "id": identifiers,
            "text_sha256": ["a" * 64] * len(identifiers),
            "token_sha256": ["b" * 64] * len(identifiers),
            "token_count": np.ones(len(identifiers), dtype=np.int64),
            "n": [[0.1]] * len(identifiers),
            "h": [[0.2]] * len(identifiers),
            "r": [[0.3]] * len(identifiers),
        })
        model_entries = {
            e8.QWEN_8B["repo_id"]: {"local_path": "/synthetic/qwen8", "resolved_commit_sha": "8" * 40},
            e8.QWEN_17B["repo_id"]: {"local_path": "/synthetic/qwen17", "resolved_commit_sha": "1" * 40},
        }

        def parquet_bytes(frame):
            payload = io.BytesIO()
            frame.to_parquet(payload, index=False, compression="zstd")
            return payload.getvalue()

        def seed_cache(volume_root):
            alignment_dir = e8._alignment_cache_path(volume_root)
            e8.write_immutable_artifacts(
                alignment_dir,
                {"alignment.parquet": parquet_bytes(alignment_frame)},
                metadata={"experiment_id": "E8b_tokenizer_alignment", "feature_config_digest": "c" * 64},
            )
            alignment_manifest_sha = e8._sha256_file(alignment_dir / "artifact_manifest.json")
            score_dirs = {}
            for spec in (e8.QWEN_8B, e8.QWEN_17B):
                digest = e8._score_cache_config_digest(
                    spec["model_key"], model_entries[spec["repo_id"]]["resolved_commit_sha"],
                    alignment_manifest_sha,
                )
                score_dir = e8._score_cache_directory(
                    spec["model_key"], digest, volume_root=volume_root,
                )
                e8.write_immutable_artifacts(
                    score_dir,
                    {"token_scores.parquet": parquet_bytes(score_frame)},
                    metadata={
                        "experiment_id": f"E8b_token_scores_{spec['model_key']}",
                        "model_key": spec["model_key"],
                        "feature_config_digest": digest,
                    },
                )
                score_dirs[spec["model_key"]] = score_dir
            config_body = {
                "qwen3_8b_revision": model_entries[e8.QWEN_8B["repo_id"]]["resolved_commit_sha"],
                "qwen3_1p7b_revision": model_entries[e8.QWEN_17B["repo_id"]]["resolved_commit_sha"],
                "window_policy": {"max_positions": e8.WINDOW_POSITIONS, "stride": e8.WINDOW_STRIDE},
                "feature_names": [*e8.E8B_PAIRED_FEATURE_NAMES, *e8.E8B_SINGLE_FEATURE_NAMES],
                "token_score_manifests": [
                    e8._sha256_file(score_dirs[e8.QWEN_8B["model_key"]] / "artifact_manifest.json"),
                    e8._sha256_file(score_dirs[e8.QWEN_17B["model_key"]] / "artifact_manifest.json"),
                ],
            }
            dense_digest = e8._sha256_bytes(e8._canonical_json(config_body))
            dense_dir = Path(volume_root) / "runs/NTL-R06A/W2/shared/E8b_dense" / dense_digest
            e8.write_immutable_artifacts(
                dense_dir,
                {"dense_features.parquet": parquet_bytes(pd.DataFrame({"id": identifiers}))},
                metadata={
                    "experiment_id": "E8b_cross_scale_and_single_scale_features",
                    "feature_config_digest": dense_digest,
                },
            )
            return {
                "alignment_dir": alignment_dir,
                "score_dirs": score_dirs,
                "dense_dir": dense_dir,
            }

        cases = (
            "missing_alignment_manifest",
            "tampered_alignment_sha",
            "missing_qwen8_score_manifest",
            "tampered_qwen17_score_sha",
            "missing_dense_manifest",
        )
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                volume_root = Path(directory)
                paths = seed_cache(volume_root)
                if case == "missing_alignment_manifest":
                    (paths["alignment_dir"] / "artifact_manifest.json").unlink()
                elif case == "tampered_alignment_sha":
                    target = paths["alignment_dir"] / "alignment.parquet"
                    target.write_bytes(target.read_bytes() + b"tampered")
                elif case == "missing_qwen8_score_manifest":
                    (paths["score_dirs"][e8.QWEN_8B["model_key"]] / "artifact_manifest.json").unlink()
                elif case == "tampered_qwen17_score_sha":
                    target = paths["score_dirs"][e8.QWEN_17B["model_key"]] / "token_scores.parquet"
                    target.write_bytes(target.read_bytes() + b"tampered")
                else:
                    (paths["dense_dir"] / "artifact_manifest.json").unlink()
                with mock.patch.object(e8, "_verified_e8_model", side_effect=lambda repo: model_entries[repo]):
                    with self.assertRaises(e8.DataContractError):
                        e8._build_e8b_feature_cache_remote(
                            reuse_cached_a10_features=True,
                            volume_root=volume_root,
                        )

    def test_precomparison_pull_verifies_fold_and_aggregate_seals_first(self):
        class FakeVolume:
            def __init__(self, files):
                self.files = files
                self.reloaded = False

            def reload(self):
                self.reloaded = True

            def read_file(self, relative):
                return iter([self.files[relative]])

        attempt = "synthetic-precomparison"
        experiment = "E8a_B04_lexical_stylometry_fertility"
        fold_root = f"/vol/runs/NTL-R06A/W2/config/{experiment}/{attempt}/outer_0"
        aggregate_root = f"/vol/runs/NTL-R06A/W2/config/{experiment}/{attempt}"
        volume_files = {}

        def seal(root, manifest_name, file_payloads):
            files = []
            for name, payload in file_payloads.items():
                files.append({
                    "path": name,
                    "size_bytes": len(payload),
                    "sha256": e8._sha256_bytes(payload),
                })
                volume_files[f"{root.removeprefix('/vol/')}/{name}"] = payload
            manifest = {
                **e8._scope_metadata(),
                "attempt_id": attempt,
                "experiment_id": experiment,
                "files": files,
            }
            payload = json.dumps(manifest, sort_keys=True).encode()
            volume_files[f"{root.removeprefix('/vol/')}/{manifest_name}"] = payload
            return e8._sha256_bytes(payload)

        fold_manifest_sha = seal(
            fold_root,
            "artifact_manifest.json",
            {"fold_oof.parquet": b"synthetic-fold-oof", "fold_report.json": b"{}", "numeric_state.json": b"{}"},
        )
        aggregate_manifest_sha = seal(
            aggregate_root,
            "aggregate_manifest.json",
            {"oof.parquet": b"synthetic-aggregate-oof", "metrics.json": b"{}", "timing.json": b"{}"},
        )
        fold = {
            "artifact_path": fold_root,
            "artifact_manifest_sha256": fold_manifest_sha,
            "experiment_id": experiment,
        }
        aggregate = {
            "base_path": aggregate_root,
            "manifest_sha256": aggregate_manifest_sha,
            "experiment_id": experiment,
        }
        with tempfile.TemporaryDirectory() as directory:
            volume = FakeVolume(volume_files)
            pulled = e8.pull_e8_precomparison_artifacts(
                {"e8a": [fold]},
                [aggregate],
                attempt_id=attempt,
                volume=volume,
                project_root=Path(directory),
            )
            self.assertTrue(volume.reloaded)
            self.assertEqual(pulled["pulled_artifact_count"], 8)
            local_root = Path(directory) / "runs/NTL-R06A/W2/E8" / attempt
            self.assertTrue((local_root / Path(fold_root).relative_to("/vol/runs/NTL-R06A/W2") / "artifact_manifest.json").is_file())
            self.assertTrue((local_root / Path(aggregate_root).relative_to("/vol/runs/NTL-R06A/W2") / "metrics.json").is_file())

    def test_precomparison_pull_rejects_invalid_utf8_manifest(self):
        class FakeVolume:
            def __init__(self, payload):
                self.payload = payload

            def reload(self):
                pass

            def read_file(self, relative):
                return iter([self.payload])

        payload = b"\xff\xfe\x00"
        attempt = "synthetic-invalid-manifest"
        experiment = "E8a_B04_lexical_stylometry_fertility"
        fold_root = f"/vol/runs/NTL-R06A/W2/config/{experiment}/{attempt}/outer_0"
        volume = FakeVolume(payload)
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(e8.DataContractError, "pre-comparison fold manifest is malformed"):
                e8.pull_e8_precomparison_artifacts(
                    {"e8a": [{
                        "artifact_path": fold_root,
                        "artifact_manifest_sha256": e8._sha256_bytes(payload),
                        "experiment_id": experiment,
                    }]},
                    [],
                    attempt_id=attempt,
                    volume=volume,
                    project_root=Path(directory),
                )
        with mock.patch.object(e8, "_run_modal_wave2_e8_body", side_effect=RuntimeError("synthetic failure")), \
             mock.patch.object(e8, "wait_for_modal_container_drain", return_value={"status": "DRAINED"}) as drain:
            with self.assertRaisesRegex(RuntimeError, "synthetic failure"):
                e8._run_modal_wave2_e8()
        drain.assert_called_once()

    def test_modal_drain_lists_apps_even_if_container_list_fails(self):
        failed_container_call = e8.subprocess.CalledProcessError(1, ["modal", "container", "list", "--json"])
        successful_app_call = mock.Mock(stdout="[]")
        with mock.patch.object(
            e8.subprocess,
            "run",
            side_effect=[failed_container_call, successful_app_call],
        ) as run:
            snapshot = e8._read_modal_drain_snapshot("modal", command_timeout_seconds=30.0)
        self.assertIn("containers", snapshot["errors"])
        self.assertEqual(snapshot["apps"], [])
        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args_list[1].args[0], ["modal", "app", "list", "--json"])
        self.assertEqual([call.kwargs["timeout"] for call in run.call_args_list], [30.0, 30.0])

    def test_modal_drain_allows_only_one_ephemeral_caller_until_cli_exit(self):
        snapshot = {
            "containers": [],
            "apps": [{"app_name": e8.APP_NAME, "state": "ephemeral"}],
            "errors": {},
        }
        with mock.patch.object(e8, "_read_modal_drain_snapshot", return_value=snapshot):
            report = e8.wait_for_modal_container_drain(
                timeout_seconds=90.0,
                cli_path="modal",
            )
            self.assertEqual(report["status"], "EPHEMERAL_CALLER_PENDING_CLI_EXIT")
            self.assertEqual(report["ephemeral_caller_apps_pending_cli_exit"], 1)
        with mock.patch.object(e8, "_read_modal_drain_snapshot") as read_snapshot:
            read_snapshot.return_value = {
                "containers": [],
                "apps": [{"app_name": e8.APP_NAME, "state": "stopped", "tasks": 0}],
                "errors": {},
            }
            stopped_report = e8.wait_for_modal_container_drain(
                timeout_seconds=90.0,
                cli_path="modal",
                verify_post_exit=True,
            )
            self.assertEqual(stopped_report["status"], "DRAINED")
            self.assertEqual(stopped_report["verification_mode"], "post_exit")

            rejected_rows = (
                {"app_name": e8.APP_NAME, "state": "ephemeral", "tasks": 0},
                {"app_name": e8.APP_NAME, "state": "running", "tasks": 0},
                {"app_name": e8.APP_NAME, "state": "deployed", "tasks": 0},
                {"app_name": e8.APP_NAME, "state": "stopped", "tasks": 0, "deployed": True},
                {"app_name": e8.APP_NAME, "state": "stopped", "tasks": 0, "is_ephemeral": True},
                {"app_name": e8.APP_NAME, "state": "stopped", "tasks": 1},
                {"app_name": e8.APP_NAME, "state": "stopped", "tasks": -1},
            )
            for app_row in rejected_rows:
                read_snapshot.return_value = {
                    "containers": [], "apps": [app_row], "errors": {},
                }
                with self.subTest(app_row=app_row), self.assertRaises(e8.DataContractError):
                    e8.wait_for_modal_container_drain(
                        timeout_seconds=90.0,
                        cli_path="modal",
                        verify_post_exit=True,
                    )

            read_snapshot.return_value = {
                "containers": [{"app_name": "unrelated-workspace-app", "state": "running"}],
                "apps": [{"app_name": e8.APP_NAME, "state": "stopped", "tasks": 0}],
                "errors": {},
            }
            with self.assertRaisesRegex(e8.DataContractError, "active app/container state"):
                e8.wait_for_modal_container_drain(
                    timeout_seconds=90.0,
                    cli_path="modal",
                    verify_post_exit=True,
                )

    def test_unseen_word_ngrams_do_not_enter_fit_vocabulary(self):
        train = ["alpha beta", "alpha gamma", "delta beta"]
        vectorizer = e8._make_vectorizer("word", min_df=1)
        _, fitted = e8._fit_vectorizer(vectorizer, train)
        before = dict(fitted.vocabulary_)
        transformed = e8._transform_vectorizer(fitted, ["quasar unseen-token"])
        self.assertEqual(before, fitted.vocabulary_)
        self.assertEqual(transformed.nnz, 0)

    def test_zero_word_stylometry_and_fertility_are_finite(self):
        styles = e8.compute_style_features("")
        self.assertEqual(styles.shape, (len(e8.STYLE_FEATURE_NAMES),))
        self.assertTrue(np.isfinite(styles).all())
        self.assertEqual(styles[2], 0.0)
        tokenizers = {name: _TinyTokenizer() for name in e8.TOKENIZER_ORDER}
        fertility = e8.compute_fertility_features("", tokenizers)
        self.assertTrue(np.isfinite(fertility).all())
        self.assertEqual(fertility[0], 0.0)
        self.assertEqual(fertility[3], 0.0)

    def test_blank_training_text_uses_zero_width_lexical_views(self):
        labels = [label for label in e8.CANONICAL_LABELS for _ in range(2)]
        dense = np.ones((len(labels), 2), dtype=np.float64)
        states = e8.fit_e8a_learners(
            [""] * len(labels), dense, labels, np.ones(len(labels)), seed=7,
        )
        for name in ("lr", "svc"):
            state = states[name]
            self.assertIsInstance(state.word_vectorizer, e8._EmptyVectorizer)
            self.assertIsInstance(state.char_vectorizer, e8._EmptyVectorizer)
            self.assertEqual(e8._state_matrix(state, [""] * 3, dense[:3]).nnz, 0)
        self.assertTrue(states["hgb"].dense_only)

    def test_fit_only_scaler_clips_outliers_without_changing_fit_state(self):
        train = np.asarray([[2.0, 7.0, -1.0], [4.0, 7.0, 1.0], [6.0, 7.0, 3.0]])
        state = e8.fit_dense_scaler(train)
        mean_before = state["mean"].copy()
        scale_before = state["scale"].copy()
        heldout = e8.transform_dense_scaler(state, [[1e12, -1e12, 1e12]])
        np.testing.assert_array_equal(state["mean"], mean_before)
        np.testing.assert_array_equal(state["scale"], scale_before)
        self.assertEqual(state["scale"][1], 1.0)
        self.assertEqual(float(heldout.max()), 8.0)
        self.assertEqual(float(heldout.min()), -8.0)

    def test_constant_feature_dense_hgb_is_dense_only(self):
        labels = [label for label in e8.CANONICAL_LABELS for _ in range(2)]
        matrix = np.ones((len(labels), 3), dtype=np.float64)
        weights = np.ones(len(labels), dtype=np.float64)
        fitted = e8.fit_dense_learners(matrix, labels, weights, seed=31, learner_names=("hgb",))
        model = fitted["hgb"]
        self.assertTrue(model.dense_only)
        self.assertEqual(model.estimator.n_features_in_, matrix.shape[1])
        self.assertIsNone(model.word_vectorizer)
        self.assertIsNone(model.char_vectorizer)
        np.testing.assert_array_equal(
            e8.transform_dense_scaler(model.dense_scaler, matrix),
            np.zeros_like(matrix),
        )

    def test_heldout_outlier_does_not_change_scaler_or_fitted_hgb_trees(self):
        labels = [label for label in e8.CANONICAL_LABELS for _ in range(3)]
        class_index = np.repeat(np.arange(len(e8.CANONICAL_LABELS)), 3)
        matrix = np.column_stack((class_index.astype(np.float64), np.ones(len(labels))))
        state = e8.fit_dense_learners(
            matrix, labels, np.ones(len(labels)), seed=13, learner_names=("hgb",),
        )["hgb"]
        before_scaler = {
            key: np.asarray(value).copy() if isinstance(value, np.ndarray) else value
            for key, value in state.dense_scaler.items()
        }
        before_trees = e8._serialize_hgb(state.estimator)
        self.assertTrue(any(
            not node["leaf"]
            for iteration in before_trees["trees"]
            for class_trees in iteration
            for node in class_trees
        ))
        e8.learner_raw_scores(state, None, [[1e12, -1e12]])
        np.testing.assert_array_equal(state.dense_scaler["mean"], before_scaler["mean"])
        np.testing.assert_array_equal(state.dense_scaler["scale"], before_scaler["scale"])
        self.assertEqual(e8._serialize_hgb(state.estimator), before_trees)
        replay = e8.assert_json_replay(
            state,
            texts=None,
            dense_features=matrix[:12],
            temperature=1.23,
            schema_digest="synthetic-hgb-schema",
        )
        self.assertLessEqual(replay["max_abs_probability_delta"], 1e-6)

    def test_calibrator_provenance_excludes_each_scored_prompt(self):
        prompts = [f"p-{index:02d}" for index in range(40)]
        blocks = {fold: prompts[fold * 10:(fold + 1) * 10] for fold in range(4)}
        good = [
            {
                "predicted_prompt": prompt,
                "fit_prompt_ids": [candidate for candidate in prompts if candidate not in blocks[fold]],
                "inner_fold": fold,
            }
            for fold, block_prompts in blocks.items()
            for prompt in block_prompts
        ]
        e8.validate_calibrator_provenance(good, prompts, block_to_prompts=blocks)
        contaminated = [dict(item) for item in good]
        contaminated[1] = {**contaminated[1], "fit_prompt_ids": prompts[:31]}
        with self.assertRaises(e8.DataContractError):
            e8.validate_calibrator_provenance(contaminated, prompts, block_to_prompts=blocks)
        too_short = [dict(item) for item in good]
        too_short[0] = {**too_short[0], "fit_prompt_ids": prompts[1:30]}
        with self.assertRaises(e8.DataContractError):
            e8.validate_calibrator_provenance(too_short, prompts, block_to_prompts=blocks)
        outer_k_contamination = [dict(item) for item in good]
        outer_k_contamination[0] = {
            **outer_k_contamination[0],
            "fit_prompt_ids": [*good[0]["fit_prompt_ids"][:-1], "outer-k-prompt"],
        }
        with self.assertRaises(e8.DataContractError):
            e8.validate_calibrator_provenance(outer_k_contamination, prompts, block_to_prompts=blocks)
        peer_contamination = [dict(item) for item in good]
        first_block_peer = blocks[0][1]
        peer_contamination[0] = {
            **good[0],
            "fit_prompt_ids": [*good[0]["fit_prompt_ids"][:-1], first_block_peer],
        }
        with self.assertRaises(e8.DataContractError):
            e8.validate_calibrator_provenance(peer_contamination, prompts, block_to_prompts=blocks)

    def test_exact_dev_split_row_join(self):
        dev = pd.DataFrame({
            "id": [f"id-{i}" for i in range(5)],
            "prompt_id": [f"prompt-{i}" for i in range(5)],
            "r06_dev_fold": [0, 1, 2, 3, 4],
        })
        split = dev.rename(columns={"r06_dev_fold": "fold"}).copy()
        split["partition"] = "dev_50"
        split = pd.concat([
            split,
            pd.DataFrame({
                "id": ["held-1", "held-2"],
                "prompt_id": ["held-prompt-1", "held-prompt-2"],
                "fold": [0, 1],
                "partition": ["holdout_100", "lockbox"],
            }),
        ], ignore_index=True)
        e8.validate_dev_split_join(dev, split)
        split.loc[2, "prompt_id"] = "wrong-prompt"
        with self.assertRaises(e8.DataContractError):
            e8.validate_dev_split_join(dev, split)

    def test_token_hash_binds_ids_and_byte_spans(self):
        first = e8.token_alignment_hash([4, 9], [[0, 2], [2, 5]])
        self.assertEqual(first, e8.token_alignment_hash([4, 9], [[0, 2], [2, 5]]))
        self.assertNotEqual(first, e8.token_alignment_hash([4, 9], [[0, 1], [2, 5]]))
        self.assertNotEqual(first, e8.token_alignment_hash([4, 10], [[0, 2], [2, 5]]))
        with self.assertRaises(e8.DataContractError):
            e8.token_alignment_hash([4], [[0, 1], [1, 2]])

    def test_cross_scale_tokenizer_alignment_checks_vocab_ids_and_spans(self):
        aligned = e8.verify_tokenizer_alignment(
            _TinyTokenizer(), _TinyTokenizer(), ["abc", "x y", ""],
        )
        self.assertEqual(aligned["status"], "ALIGNED")
        self.assertEqual(aligned["rows"], 3)
        with self.assertRaises(e8.DataContractError):
            e8.verify_tokenizer_alignment(
                _TinyTokenizer(), _TinyTokenizer(offset_shift=1), ["abc"],
            )
        different_vocab = _TinyTokenizer(vocab={"a": 0, "b": 7})
        with self.assertRaises(e8.DataContractError):
            e8.verify_tokenizer_alignment(_TinyTokenizer(), different_vocab, ["abc"])


class CalibrationAndWindowContracts(unittest.TestCase):
    def test_hand_computed_n_h_r_on_tied_logits(self):
        logits = np.asarray([0.0, 1.0, 1.0], dtype=np.float64)
        nll, entropy, rank = e8.nhr_from_logits(logits, target_id=1)
        log_z = np.log(1.0 + 2.0 * np.e)
        probabilities = np.asarray([1.0, np.e, np.e]) / (1.0 + 2.0 * np.e)
        expected_entropy = log_z - float(np.dot(probabilities, logits))
        self.assertAlmostEqual(nll, log_z - 1.0, places=12)
        self.assertAlmostEqual(entropy, expected_entropy, places=12)
        self.assertEqual(rank, 1)  # The tied top logits share rank one.
        self.assertEqual(e8.nhr_from_logits(logits, target_id=0)[2], 3)

    def test_overlapping_windows_score_each_target_once(self):
        for count in (0, 1, 319, 320, 321, 480, 481, 1000):
            windows = e8.plan_teacher_forced_windows(count)
            targets = [target for window in windows for target in window.target_indices]
            self.assertEqual(targets, list(range(count)))
            self.assertEqual(len(targets), len(set(targets)))
            for window in windows:
                self.assertLessEqual(window.input_end - window.input_start, 320)
                self.assertEqual(
                    len(window.target_indices),
                    len(window.logit_positions),
                )
                self.assertTrue(all(
                    0 <= position < window.input_end - window.input_start
                    for position in window.logit_positions
                ))

    def test_empty_content_summary_is_zero_with_one_flag(self):
        empty = {name: [] for name in e8.NHR_NAMES}
        paired, single = e8.cross_scale_fingerprint_features(
            empty, empty, empty_content=True,
        )
        self.assertEqual(paired.shape, (85,))
        self.assertEqual(single.shape, (22,))
        np.testing.assert_array_equal(paired[:-1], np.zeros(84))
        np.testing.assert_array_equal(single[:-1], np.zeros(21))
        self.assertEqual(paired[-1], 1.0)
        self.assertEqual(single[-1], 1.0)

    def test_d2_weights_obey_exact_two_to_one_class_mass(self):
        labels, official = [], []
        for label in e8.CANONICAL_LABELS:
            labels.extend((label, label))
            official.extend((True, False))
        weights = e8.compute_d2_weights(labels, official)
        self.assertAlmostEqual(float(weights.sum()), len(labels), places=12)
        for index in range(0, len(labels), 2):
            self.assertAlmostEqual(weights[index] / weights[index + 1], 2.0, places=12)

    def test_prompt_cluster_bootstrap_is_paired_and_deterministic(self):
        truth = pd.DataFrame({
            "id": [f"{prompt}-{label_index}" for prompt in ("p-a", "p-b") for label_index in range(18)],
            "prompt_id": [prompt for prompt in ("p-a", "p-b") for _ in range(18)],
            "model": [label for _prompt in ("p-a", "p-b") for label in e8.CANONICAL_LABELS],
        })
        correct = np.tile(np.eye(18, dtype=np.float64), (2, 1))
        uniform = np.full((36, 18), 1.0 / 18.0, dtype=np.float64)
        first = e8.compute_paired_prompt_bootstrap(
            truth, correct, uniform, comparison="synthetic", n_resamples=100, seed=9,
        )
        second = e8.compute_paired_prompt_bootstrap(
            truth, correct, uniform, comparison="synthetic", n_resamples=100, seed=9,
        )
        self.assertEqual(first, second)
        self.assertEqual(len(first), 2)
        self.assertAlmostEqual(first[0]["mean_delta"], 17.0 / 18.0)
        self.assertLess(first[1]["mean_delta"], 0.0)


class JsonReplayAndOutputContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = [label for label in e8.CANONICAL_LABELS for _ in range(3)]
        cls.texts = [
            f"label{label_index} sample{replica} token{label_index} common"
            for label_index in range(len(e8.CANONICAL_LABELS))
            for replica in range(3)
        ]
        y = np.repeat(np.arange(len(e8.CANONICAL_LABELS)), 3).astype(np.float64)
        cls.dense = np.column_stack((y, np.arange(len(y)) % 4, np.ones(len(y))))
        cls.weights = np.ones(len(y), dtype=np.float64)
        cls.learners = e8.fit_e8a_learners(
            cls.texts,
            cls.dense,
            cls.labels,
            cls.weights,
            seed=19,
            word_min_df=1,
            char_min_df=1,
        )

    def test_json_replay_lr_svc_hgb_with_raw_text_and_verified_rows(self):
        for name, state in self.learners.items():
            with self.subTest(learner=name):
                result = e8.assert_json_replay(
                    state,
                    texts=self.texts[:12],
                    dense_features=self.dense[:12],
                    temperature=1.31,
                    schema_digest="synthetic-schema-sha",
                    feature_names=("x0", "x1", "x2"),
                )
                self.assertLessEqual(result["max_abs_probability_delta"], 1e-6)
                self.assertTrue(result["identical_argmax"])
                encoded = json.dumps(result["numeric_state"], allow_nan=False)
                self.assertTrue(encoded)
                replayed = e8.replay_json_from_raw(
                    result["numeric_state"],
                    texts=self.texts[:12],
                    dense_features=self.dense[:12],
                )
                self.assertEqual(replayed.shape, (12, 18))

    def test_lr_and_hgb_scores_are_log_probabilities(self):
        for name in ("lr", "hgb"):
            state = self.learners[name]
            texts = self.texts[:9] if name == "lr" else None
            matrix = e8._state_matrix(state, texts, self.dense[:9])
            expected = np.log(np.maximum(state.estimator.predict_proba(matrix), 1e-12))
            raw = e8.learner_raw_scores(state, texts, self.dense[:9])
            np.testing.assert_allclose(raw, expected, rtol=0, atol=1e-12)

    def test_hgb_json_replay_threshold_equality_and_missing_direction(self):
        leaf = lambda value: {"leaf": True, "value": float(value)}
        root = {
            "leaf": False,
            "feature": 0,
            "threshold": 1.0,
            "left": 1,
            "right": 2,
            "missing_left": False,
            "value": 0.0,
        }
        first_tree = [root, leaf(10.0), leaf(20.0)]
        class_trees = [first_tree] + [[leaf(0.0)] for _ in range(17)]
        payload = {"baseline": [0.0] * 18, "trees": [class_trees]}
        scores = e8._replay_hgb_scores(payload, [[1.0], [1.01], [np.nan]])
        self.assertEqual(scores[0, 0], 10.0)  # Equality uses the left child.
        self.assertEqual(scores[1, 0], 20.0)
        self.assertEqual(scores[2, 0], 20.0)  # The serialized missing branch is honored.

    def test_oof_schema_metadata_and_bare_label_metrics_adapter(self):
        identity = pd.DataFrame({
            "id": [f"id-{i}" for i in range(18)],
            "prompt_id": ["prompt-0"] * 18,
            "r06_dev_fold": [0] * 18,
            "model": list(e8.CANONICAL_LABELS),
        })
        probabilities = np.eye(18, dtype=np.float64)
        oof = e8.make_oof_frame(identity, probabilities)
        e8.check_oof_frame(oof, expected_rows=18)
        self.assertEqual(oof.columns[5], f"prob_{e8.CANONICAL_LABELS[0]}")
        payload = e8.serialize_oof_parquet(oof, experiment_id="synthetic-e8")
        import pyarrow.parquet as pq
        import io

        metadata = pq.read_schema(io.BytesIO(payload)).metadata
        self.assertEqual(metadata[b"training_scope"], b"LOCAL_RESEARCH_ONLY")
        self.assertEqual(
            metadata[b"competition_submission_scope_status"],
            b"NOT_SUBMISSION_CLEARED",
        )
        result = e8.metrics_adapter(identity[["id", "model"]], oof)
        self.assertAlmostEqual(result["balanced_accuracy_18"], 1.0)
        wrong = oof.copy()
        wrong = wrong[["id", "prompt_id", "r06_dev_fold", "model", "pred_model", *[
            f"prob_{label}" for label in reversed(e8.CANONICAL_LABELS)
        ]]]
        with self.assertRaises(e8.DataContractError):
            e8.check_oof_frame(wrong)

    def test_immutable_artifact_manifest_is_written_last_and_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "outer_0"
            manifest = e8.write_immutable_artifacts(
                root,
                {"fold_report.json": b"{}", "numeric_state.json": b'{"x":1}'},
                metadata={"experiment_id": "synthetic", "outer_fold": 0},
            )
            self.assertTrue((root / "artifact_manifest.json").is_file())
            self.assertEqual(len(manifest["files"]), 2)
            checked = e8.verify_immutable_artifacts(root)
            self.assertEqual(checked["files"], manifest["files"])
            with self.assertRaises(FileExistsError):
                e8.write_immutable_artifacts(
                    root,
                    {"fold_report.json": b"replacement"},
                    metadata={"experiment_id": "synthetic", "outer_fold": 0},
                )

    def test_cache_verification_rejects_non_object_and_incomplete_manifest_inventory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "json_array_manifest"
            root.mkdir()
            (root / "artifact_manifest.json").write_text("[]", encoding="utf-8")
            with self.assertRaisesRegex(e8.DataContractError, "root must be an object"):
                e8.verify_immutable_artifacts(root)
            with self.assertRaisesRegex(e8.DataContractError, "root must be an object"):
                e8._verified_cache_frame(root, "dense_features.parquet", expected_digest="d" * 64)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "invalid_utf8_manifest"
            root.mkdir()
            (root / "artifact_manifest.json").write_bytes(b"\xff\xfe\x00")
            with self.assertRaisesRegex(e8.DataContractError, "missing or malformed"):
                e8.verify_immutable_artifacts(root)
            with self.assertRaisesRegex(e8.DataContractError, "missing or malformed"):
                e8._verified_cache_frame(root, "dense_features.parquet", expected_digest="d" * 64)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "unlisted_parquet"
            e8.write_immutable_artifacts(
                root,
                {"feature_report.json": b"{}"},
                metadata={"feature_config_digest": "d" * 64},
            )
            (root / "dense_features.parquet").write_bytes(b"not in manifest inventory")
            with self.assertRaisesRegex(e8.DataContractError, "lacks SHA-256 inventory entry"):
                e8.verify_immutable_artifacts(root)
            with self.assertRaisesRegex(
                e8.DataContractError,
                "feature cache manifest lacks SHA-256 inventory entry for dense_features.parquet",
            ):
                e8._verified_cache_frame(root, "dense_features.parquet", expected_digest="d" * 64)

    def test_pull_checks_sealed_artifacts_before_publishing_local_summaries(self):
        class FakeVolume:
            def __init__(self, files):
                self.files = files
                self.reloaded = False

            def reload(self):
                self.reloaded = True

            def read_file(self, relative):
                return iter([self.files[relative]])

        def record(path, payload):
            return {"path": path, "size_bytes": len(payload), "sha256": e8._sha256_bytes(payload)}

        attempt = "synthetic-attempt"
        aggregate_root = f"/vol/runs/NTL-R06A/W2/config/E8a/{attempt}"
        registered_root = f"/vol/runs/NTL-R06A/W2/registered_e8_comparisons/{attempt}"
        aggregate_files = {
            "oof.parquet": b"tiny synthetic OOF payload",
            "metrics.json": b'{"metrics":{}}\n',
            "timing.json": b'{"timing":{}}\n',
            "comparisons.json": b'{"comparisons":{}}\n',
        }
        aggregate_manifest = {
            **e8._scope_metadata(),
            "files": [
                {
                    "path": name,
                    "size_bytes": len(aggregate_files[name]),
                    "sha256": e8._sha256_bytes(aggregate_files[name]),
                }
                for name in ("oof.parquet", "metrics.json", "timing.json")
            ],
        }
        aggregate_files["aggregate_manifest.json"] = (
            json.dumps(aggregate_manifest, sort_keys=True).encode("utf-8")
        )
        comparison_seal = {
            **e8._scope_metadata(),
            "files": {
                "comparisons.json": {
                    "size_bytes": len(aggregate_files["comparisons.json"]),
                    "sha256": e8._sha256_bytes(aggregate_files["comparisons.json"]),
                }
            },
        }
        aggregate_files["registered_comparison_manifest.json"] = (
            json.dumps(comparison_seal, sort_keys=True).encode("utf-8")
        )
        registered_files = {
            "metrics.csv": b"method,balanced_accuracy_18\nsynthetic,1.0\n",
            "paired_bootstrap.csv": b"comparison,metric\nsynthetic,balanced_accuracy_18\n",
        }
        root_manifest = {
            "format": "ntl_r06a_wave2_e8_comparison_artifact_manifest_v1",
            "files": [record(name, payload) for name, payload in registered_files.items()],
        }
        registered_files["artifact_manifest.json"] = json.dumps(root_manifest, sort_keys=True).encode("utf-8")
        files = {
            **{f"runs/NTL-R06A/W2/config/E8a/{attempt}/{name}": payload for name, payload in aggregate_files.items()},
            **{f"runs/NTL-R06A/W2/registered_e8_comparisons/{attempt}/{name}": payload for name, payload in registered_files.items()},
        }
        inventory = [
            record(f"{aggregate_root}/{name}", payload)
            for name, payload in aggregate_files.items()
        ] + [
            record(f"{registered_root}/{name}", payload)
            for name, payload in registered_files.items()
        ]
        report = {
            "status": "E8_REGISTERED_COMPARISONS_COMMITTED",
            "artifact_files": inventory,
            "summary_metrics_csv_path": f"{registered_root}/metrics.csv",
            "paired_bootstrap_csv_path": f"{registered_root}/paired_bootstrap.csv",
            "metrics": {"synthetic": {"balanced_accuracy_18": 1.0}},
            "comparisons": {"synthetic": {"gate": {"passed": True}}},
            "timing": {"synthetic_wall_seconds": 0.1},
            "registered_manifest_sha256": e8._sha256_bytes(files[f"runs/NTL-R06A/W2/registered_e8_comparisons/{attempt}/artifact_manifest.json"]),
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            volume = FakeVolume(files)
            result = e8.pull_e8_artifacts_to_local(
                report,
                attempt_id=attempt,
                volume=volume,
                project_root=root,
            )
            self.assertTrue(volume.reloaded)
            self.assertEqual(result["pulled_artifact_count"], len(inventory))
            self.assertTrue((root / "runs/NTL-R06A/W2/E8" / attempt).is_dir())
            self.assertTrue((root / "research/NTL-R06A/artifacts/wave2_e8_summary.json").is_file())
            self.assertTrue((root / "research/NTL-R06A/artifacts/wave2_e8_metrics.csv").is_file())
            self.assertTrue((root / "research/NTL-R06A/artifacts/wave2_e8_paired_bootstrap.csv").is_file())

    def test_post_run_pull_rejects_invalid_utf8_manifests(self):
        class FakeVolume:
            def __init__(self, files):
                self.files = files

            def reload(self):
                pass

            def read_file(self, relative):
                return iter([self.files[relative]])

        attempt = "synthetic-invalid-manifest"
        corrupt_payload = b"\xff\xfe\x00"
        manifest_paths = (
            (
                "aggregate_manifest.json",
                f"/vol/runs/NTL-R06A/W2/config/E8a/{attempt}/aggregate_manifest.json",
                "pulled aggregate manifest is malformed",
            ),
            (
                "registered_comparison_manifest.json",
                f"/vol/runs/NTL-R06A/W2/config/E8a/{attempt}/registered_comparison_manifest.json",
                "pulled comparison manifest is malformed",
            ),
            (
                "artifact_manifest.json",
                f"/vol/runs/NTL-R06A/W2/registered_e8_comparisons/{attempt}/artifact_manifest.json",
                "pulled registered-comparison manifest is malformed",
            ),
        )
        for filename, remote_path, error in manifest_paths:
            with self.subTest(manifest=filename), tempfile.TemporaryDirectory() as directory:
                relative = Path(remote_path).relative_to("/vol").as_posix()
                volume = FakeVolume({relative: corrupt_payload})
                report = {
                    "artifact_files": [{
                        "path": remote_path,
                        "size_bytes": len(corrupt_payload),
                        "sha256": e8._sha256_bytes(corrupt_payload),
                    }],
                }
                with self.assertRaisesRegex(e8.DataContractError, error):
                    e8.pull_e8_artifacts_to_local(
                        report,
                        attempt_id=attempt,
                        volume=volume,
                        project_root=Path(directory),
                    )


if __name__ == "__main__":
    unittest.main()
