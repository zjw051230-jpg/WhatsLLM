from __future__ import annotations

import ast
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r09 import contracts


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _r09_tree(root: Path) -> Path:
    result = root / "runs/NTL-R09"
    result.mkdir(parents=True, exist_ok=True)
    return result


def _nvidia_query(*, memory: int = 448, apps: str = "GPU-4, 989001, host-stub, 426"):
    return {
        "--query-gpu=index,memory.used,utilization.gpu": f"4, {memory}, 0",
        "--query-gpu=index,uuid": "4, GPU-4",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory": apps,
    }


class R09RegistryAndRosterTests(unittest.TestCase):
    def test_real_registry_memo_split_admission_and_d2_masses(self) -> None:
        registry, registry_sha = contracts.load_r09_registry(project_root=PROJECT_ROOT)
        self.assertEqual(len(registry_sha), 64)
        self.assertEqual(registry["design_memo_sha256"], contracts.R09_DESIGN_MEMO_SHA256)
        memo_bytes, memo_sha = contracts.hash_and_read_bytes(
            "research/NTL-R09/R09_DESIGN_MEMO.md",
            "r09_design_memo_md",
            project_root=PROJECT_ROOT,
        )
        self.assertTrue(memo_bytes)
        self.assertEqual(memo_sha, contracts.R09_DESIGN_MEMO_SHA256)
        self.assertEqual(registry["split_contract"]["r06_split_sha256"], contracts.R06_SPLIT_SHA256)

        frames = contracts.verify_split_and_admission_r09(PROJECT_ROOT)
        self.assertEqual({key: len(value) for key, value in frames.items()}, {"dev": 900, "p1": 2466, "p2": 767})
        self.assertEqual(frames["dev"]["prompt_id"].nunique(), 50)
        self.assertEqual(frames["p1"]["prompt_id"].nunique(), 137)
        self.assertEqual(frames["p2"]["prompt_id"].nunique(), 69)
        self.assertTrue({"prompt_id", "fold", "row_pool"}.issubset(frames["dev"].columns))
        self.assertTrue(frames["dev"]["fold"].value_counts().sort_index().eq(180).all())
        self.assertEqual(frames["dev"]["row_pool"].unique().tolist(), ["official_dev"])
        self.assertEqual(frames["p1"]["row_pool"].unique().tolist(), ["P1"])
        self.assertEqual(frames["p2"]["row_pool"].unique().tolist(), ["P2"])

        joined = pd.concat([frames["dev"], frames["p1"], frames["p2"]], ignore_index=True)
        weights = contracts.compute_d2_class_weights(
            joined["label"].astype(str).to_numpy(),
            joined["source_group"].astype(str).to_numpy(),
        )
        labels = joined["label"].astype(str).to_numpy()
        sources = joined["source_group"].astype(str).to_numpy()
        expected_mass = len(joined) / float(len(contracts.LABELS))
        for label in contracts.LABELS:
            mask = labels == label
            class_mass = float(weights[mask].sum())
            self.assertAlmostEqual(class_mass, expected_mass, places=9)
            self.assertAlmostEqual(float(weights[mask & (sources == "official")].sum()) / class_mass, 2 / 3, places=12)
            self.assertAlmostEqual(float(weights[mask & (sources != "official")].sum()) / class_mass, 1 / 3, places=12)

    def test_canonical_row_order_is_stable_and_rejects_duplicate_ids(self) -> None:
        frame = pd.DataFrame({"id": ["row-c", "row-a", "row-b"], "value": [3, 1, 2]})
        ordered = contracts.canonical_row_order(frame)
        self.assertEqual(ordered["id"].tolist(), ["row-a", "row-b", "row-c"])
        self.assertEqual(ordered["value"].tolist(), [1, 2, 3])
        self.assertEqual(frame["id"].tolist(), ["row-c", "row-a", "row-b"])
        with self.assertRaises(ValueError):
            contracts.canonical_row_order(pd.DataFrame({"id": ["same", "same"]}))

    def test_four_backbone_fp32_cache_join_order_and_nine_slice_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / "runs/NTL-R07/frozen_embeddings_v2"
            cache.mkdir(parents=True)
            refs = {
                "dev": pd.DataFrame({
                    "id": ["dev-row"], "prompt_id": ["dev-prompt"], "model": [contracts.LABELS[0]],
                    "source_group": ["official"], "r06_dev_fold": [2],
                }),
                "p1": pd.DataFrame({
                    "id": ["p1-row"], "prompt_id": ["p1-prompt"], "model": [contracts.LABELS[1]],
                    "source_group": ["p1"], "prompt_key": ["p1::p1-prompt"],
                }),
                "p2": pd.DataFrame(columns=["id", "prompt_id", "model", "source_group", "prompt_key"]),
            }
            row_index = pd.DataFrame({
                "id": ["p1-row", "dev-row"],
                "prompt_key": ["p1::p1-prompt", "dev::dev-prompt"],
                "model": [contracts.LABELS[1], contracts.LABELS[0]],
                "source_group": ["p1", "official"],
            })
            row_path = cache / "row_index.parquet"
            row_index.to_parquet(row_path, index=False)
            expected_audit: dict[str, str] = {
                "row_index.parquet": hashlib.sha256(row_path.read_bytes()).hexdigest()
            }
            source_arrays: dict[str, np.ndarray] = {}
            for index, name in enumerate(contracts.BACKBONE_ORDER):
                width = int(contracts.BACKBONE_SPECS[name]["width"])
                values = np.arange(2 * width, dtype=np.float32).reshape(2, width)
                values += np.float32(index * 100_000)
                source_arrays[name] = values
                array_path = cache / f"{name}.npy"
                with array_path.open("wb") as stream:
                    np.save(stream, values, allow_pickle=False)
                expected_audit[f"{name}.npy"] = hashlib.sha256(array_path.read_bytes()).hexdigest()

            loaded = contracts.verify_and_load_r07_cache(
                project_root=root,
                expected_audit=expected_audit,
                expected_row_count=2,
                reference_data=refs,
            )
            self.assertEqual(loaded["row_index"]["id"].tolist(), ["p1-row", "dev-row"])
            self.assertEqual(loaded["row_index"]["fold"].tolist(), [-1, 2])
            self.assertEqual(loaded["row_index"]["row_pool"].tolist(), ["P1", "official_dev"])
            self.assertEqual(loaded["row_index"].columns[:4].tolist(), ["id", "prompt_key", "model", "source_group"])
            for name in contracts.BACKBONE_ORDER:
                actual = loaded["arrays"][name]
                self.assertEqual(actual.shape, source_arrays[name].shape)
                self.assertEqual(actual.dtype, np.dtype(np.float32))
                self.assertTrue(np.isfinite(actual).all())
                np.testing.assert_array_equal(actual.view(np.uint32), source_arrays[name].view(np.uint32))
                blocks = contracts._r08.slice_backbone_all_blocks(actual, name)
                rebuilt = contracts._r08.reconstruct_from_nine_slices(blocks, name)
                np.testing.assert_array_equal(rebuilt.view(np.uint32), actual.view(np.uint32))

    def test_real_r07_cache_files_when_present(self) -> None:
        cache = PROJECT_ROOT / "runs/NTL-R07/frozen_embeddings_v2"
        required = [cache / "row_index.parquet", *(cache / f"{name}.npy" for name in contracts.BACKBONE_ORDER)]
        if not all(path.is_file() for path in required):
            self.skipTest("local R07 row index and all four frozen arrays are not present in this workspace")
        loaded = contracts.verify_and_load_r07_cache(project_root=PROJECT_ROOT)
        self.assertEqual(len(loaded["row_index"]), 4133)
        self.assertEqual(loaded["row_index"]["id"].is_unique, True)
        self.assertEqual(set(loaded["arrays"]), set(contracts.BACKBONE_ORDER))


class R09ArtifactGuardTests(unittest.TestCase):
    def _assert_rejected_before_io(self, root: Path, path: str | Path, role: str) -> None:
        with (
            mock.patch.object(contracts.os, "open", side_effect=AssertionError("os.open called")) as os_open,
            mock.patch.object(contracts.hashlib, "sha256", side_effect=AssertionError("sha256 called")) as sha,
            mock.patch("builtins.open", side_effect=AssertionError("open called")) as builtin_open,
        ):
            with self.assertRaises((ValueError, OSError)):
                contracts.open_validated_regular_binary(path, role, project_root=root)
        os_open.assert_not_called()
        sha.assert_not_called()
        builtin_open.assert_not_called()

    def test_role_table_covers_all_lanes_and_accepts_dotted_model_directories(self) -> None:
        required = {
            "r09_registry_json", "r09_manifest_json", "r09_report_json", "r09_oof_parquet",
            "r09_fit_npz", "r09_track_a_cache_npz", "r09_track_b_scores_parquet", "frozen_cache_npy",
            "row_index_parquet", "split_csv", "admission_json", "curated_parquet", "archived_oof_parquet",
            "r08_oof_parquet", "r08_diagnostics_json", "local_model_dir",
        }
        self.assertTrue(required.issubset(set(contracts.R09_ARTIFACT_ROLES)))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            model_dir = root / "models/qwen3-1.7b-base"
            model_dir.mkdir(parents=True)
            self.assertEqual(
                contracts.validate_artifact_path(model_dir, "local_model_dir", project_root=root),
                model_dir.resolve(),
            )

    def test_sibling_model_directory_exception_is_narrow_and_symlink_safe(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            workspace = Path(temp) / "WLLM/whatsllm"
            workspace.mkdir(parents=True)
            sibling_models = workspace.parent / "models"
            model_dir = sibling_models / "qwen3-1.7b-base"
            model_dir.mkdir(parents=True)
            self.assertEqual(
                contracts.validate_artifact_path(
                    "../models/qwen3-1.7b-base",
                    "local_model_dir",
                    project_root=workspace,
                ),
                model_dir.resolve(),
            )
            self.assertEqual(
                contracts.validate_artifact_path(
                    model_dir,
                    "local_model_dir",
                    project_root=workspace,
                ),
                model_dir.resolve(),
            )

            for invalid in ("../other_dir/foo", "../../models/qwen3-1.7b-base"):
                with self.subTest(path=invalid):
                    with (
                        mock.patch.object(contracts.os, "lstat", side_effect=AssertionError("lstat called")) as lstat,
                        mock.patch.object(contracts.os, "open", side_effect=AssertionError("os.open called")) as os_open,
                        mock.patch.object(contracts.hashlib, "sha256", side_effect=AssertionError("sha256 called")) as sha,
                        mock.patch("builtins.open", side_effect=AssertionError("open called")) as builtin_open,
                    ):
                        with self.assertRaises(ValueError):
                            contracts.validate_artifact_path(invalid, "local_model_dir", project_root=workspace)
                    lstat.assert_not_called()
                    os_open.assert_not_called()
                    sha.assert_not_called()
                    builtin_open.assert_not_called()

            for protected_name in ("holdout-model", "lockbox-model", "anyrouter-cache", "quarantine-cache", "train.csv"):
                with self.subTest(protected_name=protected_name):
                    with mock.patch.object(contracts.os, "lstat", side_effect=AssertionError("lstat called")) as lstat:
                        with self.assertRaises(ValueError):
                            contracts.validate_artifact_path(
                                f"../models/{protected_name}",
                                "local_model_dir",
                                project_root=workspace,
                            )
                    lstat.assert_not_called()

            outside = Path(temp) / "outside-model"
            outside.mkdir()
            link = sibling_models / "escape-model"
            link.symlink_to(outside, target_is_directory=True)
            with (
                mock.patch.object(contracts.os, "open", side_effect=AssertionError("os.open called")) as os_open,
                mock.patch.object(contracts.hashlib, "sha256", side_effect=AssertionError("sha256 called")) as sha,
                mock.patch("builtins.open", side_effect=AssertionError("open called")) as builtin_open,
            ):
                with self.assertRaises(ValueError):
                    contracts.validate_artifact_path("../models/escape-model", "local_model_dir", project_root=workspace)
            os_open.assert_not_called()
            sha.assert_not_called()
            builtin_open.assert_not_called()

    def test_sol5_path_rejections_precede_open_hash_and_deserialization(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runs_root = _r09_tree(root)
            outside = root / "outside.parquet"
            outside.write_bytes(b"not opened")

            self._assert_rejected_before_io(root, "runs/NTL-R09/wrong.json", "r09_oof_parquet")
            self._assert_rejected_before_io(root, "runs/NTL-R09/not-parquet.txt", "r09_oof_parquet")
            self._assert_rejected_before_io(root, "runs/NTL-R07/not-parquet.parquet", "r09_oof_parquet")
            self._assert_rejected_before_io(root, "runs/NTL-R09/../NTL-R09/traversal.parquet", "r09_oof_parquet")

            target = root / "outside-target.parquet"
            target.write_bytes(b"outside")
            symlink = runs_root / "symlink"
            symlink.symlink_to(target)
            self._assert_rejected_before_io(root, "runs/NTL-R09/symlink/escape.parquet", "r09_oof_parquet")

            directory = runs_root / "directory.parquet"
            directory.mkdir()
            self._assert_rejected_before_io(root, "runs/NTL-R09/directory.parquet", "r09_oof_parquet")
            fifo = runs_root / "pipe.parquet"
            os.mkfifo(fifo)
            self._assert_rejected_before_io(root, "runs/NTL-R09/pipe.parquet", "r09_oof_parquet")

            protected = [
                ("reproduction/data/official/train.csv", "split_csv"),
                ("runs/NTL-R09/result-holdout.parquet", "r09_oof_parquet"),
                ("runs/NTL-R09/result-lockbox.parquet", "r09_oof_parquet"),
                ("data/curated/NTL-R05B-DATA01/anyrouter-data.parquet", "curated_parquet"),
                ("data/curated/NTL-R05B-DATA01/quarantine-rows.parquet", "curated_parquet"),
                ("/tmp/.config/secret.json", "r09_manifest_json"),
            ]
            for path, role in protected:
                with self.subTest(path=path):
                    self._assert_rejected_before_io(root, path, role)

    def test_dirty_manifest_validates_all_paths_without_content_reads(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_root = _r09_tree(root)
            good = run_root / "good.parquet"
            good.write_bytes(b"would be a valid file")
            dirty = {
                "artifacts": [
                    {"name": "valid", "role": "r09_oof_parquet", "path": str(good)},
                    {"name": "forbidden", "role": "r09_oof_parquet", "path": "runs/NTL-R09/holdout.parquet"},
                ]
            }
            with (
                mock.patch.object(contracts.os, "open", side_effect=AssertionError("os.open called")) as os_open,
                mock.patch.object(contracts.hashlib, "sha256", side_effect=AssertionError("sha256 called")) as sha,
                mock.patch("builtins.open", side_effect=AssertionError("open called")) as builtin_open,
            ):
                with self.assertRaises(ValueError):
                    contracts.validate_manifest_entries(dirty, project_root=root, role_map={})
            os_open.assert_not_called()
            sha.assert_not_called()
            builtin_open.assert_not_called()


class R09ImmutablePublicationTests(unittest.TestCase):
    def test_attempts_publish_immutably_and_preserve_failed_partials(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            attempt_one = contracts.allocate_attempt_dir("runs/NTL-R09", project_root=root)
            attempt_two = contracts.allocate_attempt_dir("runs/NTL-R09", project_root=root)
            self.assertNotEqual(attempt_one, attempt_two)
            self.assertTrue(attempt_one.is_dir())

            published = attempt_one / "manifest.json"
            expected_sha = contracts.write_immutable_json(
                published,
                {"attempt": 0, "scope_tag": "wrong", "submission_clearance": "wrong"},
                "r09_manifest_json",
                project_root=root,
            )
            loaded = contracts.load_validated_json(published, "r09_manifest_json", project_root=root)
            self.assertEqual(loaded["scope_tag"], contracts.SCOPE_TAG)
            self.assertEqual(loaded["submission_clearance"], contracts.SUBMISSION_CLEARANCE)
            self.assertEqual(expected_sha, hashlib.sha256(published.read_bytes()).hexdigest())
            with self.assertRaises(ValueError):
                contracts.write_immutable_json(published, {"attempt": 1}, "r09_manifest_json", project_root=root)

            npz_path = attempt_one / "fit.npz"
            npz_sha = contracts.write_immutable_npz(
                npz_path,
                {"weights": np.arange(6, dtype=np.float32).reshape(2, 3)},
                "r09_fit_npz",
                project_root=root,
            )
            loaded_npz = contracts.load_validated_npz(
                npz_path,
                "r09_fit_npz",
                project_root=root,
                expected_sha256=npz_sha,
                allow_pickle=False,
            )
            np.testing.assert_array_equal(loaded_npz["weights"], np.arange(6, dtype=np.float32).reshape(2, 3))

            parquet_path = attempt_one / "oof.parquet"
            parquet_frame = pd.DataFrame({"id": ["r1", "r2"], "score": [0.2, 0.8]})
            parquet_sha = contracts.write_immutable_parquet(
                parquet_path,
                parquet_frame,
                "r09_oof_parquet",
                project_root=root,
            )
            loaded_parquet = contracts.load_validated_parquet(
                parquet_path,
                "r09_oof_parquet",
                project_root=root,
                expected_sha256=parquet_sha,
            )
            pd.testing.assert_frame_equal(loaded_parquet, parquet_frame)

            source_path = Path(contracts.__file__)
            init_path = source_path.with_name("__init__.py")
            for code_path in (source_path, init_path):
                tree = ast.parse(code_path.read_text(encoding="utf-8"))
                forbidden_calls = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Call):
                        function = node.func
                        name = function.attr if isinstance(function, ast.Attribute) else function.id if isinstance(function, ast.Name) else ""
                        if name in {"unlink", "remove", "rmtree"}:
                            forbidden_calls.append((name, node.lineno))
                self.assertEqual(forbidden_calls, [], f"forbidden cleanup call in {code_path}")

            failed_attempt = attempt_two / "partial.json"
            real_write = os.write
            write_count = 0

            def fail_after_partial(descriptor: int, data: bytes) -> int:
                nonlocal write_count
                write_count += 1
                if write_count == 1:
                    return real_write(descriptor, data[:12])
                raise OSError("simulated immutable publication failure")

            with mock.patch.object(contracts.os, "write", side_effect=fail_after_partial):
                with self.assertRaises(OSError):
                    contracts.write_immutable_json(
                        failed_attempt,
                        {"payload": "partial file remains for audit"},
                        "r09_manifest_json",
                        project_root=root,
                    )
            partials = list(attempt_two.glob("*.part"))
            self.assertEqual(len(partials), 1)
            self.assertEqual(partials[0].read_bytes(), b'{\n  "payload')
            self.assertFalse(failed_attempt.exists())

    def test_resource_ledger_is_append_only_and_stamped(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            attempt = contracts.allocate_attempt_dir("runs/NTL-R09", project_root=root)
            ledger = attempt / "resource_ledger.json"
            first = contracts.record_resource_event(ledger, {"event": "start", "threads": 16}, project_root=root)
            second = contracts.record_resource_event(ledger, {"event": "stop", "threads": 16}, project_root=root)
            lines = ledger.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            self.assertNotEqual(first, second)
            for line in lines:
                event = __import__("json").loads(line)
                self.assertEqual(event["scope_tag"], contracts.SCOPE_TAG)
                self.assertEqual(event["submission_clearance"], contracts.SUBMISSION_CLEARANCE)


class R09ArchiveReplayTests(unittest.TestCase):
    def test_real_archived_r07_and_r08_anchor_replay(self) -> None:
        replay = contracts.verify_r09_archived_anchors(PROJECT_ROOT)
        self.assertEqual(replay["status"], "ARCHIVED_R09_ANCHORS_VERIFIED")
        expected = {
            "7g": (371, None),
            "B8": (384, None),
            "C9": (406, 1.6987145069241831),
            "Row10+B8": (411, 1.6304149365639862),
        }
        for name, (hits, log_loss) in expected.items():
            self.assertEqual(int(replay["metrics"][name]["exact_hits"]), hits)
            if log_loss is not None:
                self.assertAlmostEqual(float(replay["metrics"][name]["multi_class_log_loss"]), log_loss, delta=1e-12)
        self.assertEqual(set(name for name in replay["metrics"] if name.startswith("Row")), {"Row06", "Row08", "Row09", "Row10", "Row10+B8"})


class R09ComputeSafetyTests(unittest.TestCase):
    def test_gpu4_safety_and_permanently_excluded_cards(self) -> None:
        safe = contracts.check_gpu_safety(4, query_fn=_nvidia_query())
        self.assertTrue(safe["safe"])
        self.assertEqual(safe["ignored_small_processes"][0]["used_memory_mib"], 426)
        competing = contracts.check_gpu_safety(
            4,
            query_fn=_nvidia_query(apps="GPU-4, 989002, foreign-fit, 500"),
        )
        self.assertFalse(competing["safe"])
        self.assertEqual(len(competing["competing_processes"]), 1)
        full = contracts.check_gpu_safety(4, query_fn=_nvidia_query(memory=2000, apps=""))
        self.assertFalse(full["safe"])
        for gpu in (3, 6, 7):
            query = mock.Mock(side_effect=AssertionError("excluded card must not be queried"))
            status = contracts.check_gpu_safety(gpu, query_fn=query)
            self.assertFalse(status["safe"])
            query.assert_not_called()

    def test_inflight_gpu_safety_subtracts_own_model_and_detects_foreign_process(self) -> None:
        prelaunch = contracts.check_gpu_safety(
            4,
            query_fn=_nvidia_query(memory=4350, apps=""),
            in_flight=False,
        )
        self.assertFalse(prelaunch["safe"])

        own_pid = os.getpid()
        own_and_stub = (
            f"GPU-4, {own_pid}, qwen-model, 4350\n"
            "GPU-4, 989010, host-stub, 426"
        )
        active = contracts.check_gpu_safety(
            4,
            query_fn=_nvidia_query(memory=4776, apps=own_and_stub),
            in_flight=True,
        )
        self.assertTrue(active["safe"], active["reason"])
        self.assertEqual(active["own_allocated_mib"], 4350)
        self.assertEqual(active["non_own_memory_mib"], 426)

        own_and_competitor = own_and_stub + "\nGPU-4, 989011, foreign-fit, 600"
        monitor = contracts.ContentionMonitor(
            4,
            in_flight=True,
            query_fn=_nvidia_query(memory=5376, apps=own_and_competitor),
        )
        with self.assertRaises(contracts.ComputeContentionError) as raised:
            monitor.check()
        self.assertEqual(raised.exception.status["competing_processes"][0]["used_memory_mib"], 600)

    def test_competing_process_falls_back_to_16_cpu_threads(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            selected = contracts.select_r09_device(
                4,
                fallback_cpu_threads=16,
                allow_cuda=True,
                require_threadpool_limit=True,
                query_fn=_nvidia_query(apps="GPU-4, 989003, foreign-fit, 900"),
            )
        self.assertEqual(selected["device"], "cpu")
        self.assertEqual(selected["cpu_threads"], 16)
        state = selected["threadpool_limit_state"]
        self.assertTrue(state["threadpool_limits_applied"])
        self.assertTrue(state["torch_set_num_threads"])
        self.assertTrue(all(value == "16" for value in state["environment"].values()))

    def test_contention_monitor_triggers_mid_run_without_process_actions(self) -> None:
        state = {"apps": "GPU-4, 989004, host-stub, 426"}
        time_state = {"now": 10.0}
        monitor = contracts.ContentionMonitor(
            4,
            interval_seconds=60.0,
            query_fn=lambda args: _nvidia_query(apps=state["apps"])[next(item for item in args if item.startswith("--query-"))],
            clock_fn=lambda: time_state["now"],
        )
        self.assertTrue(monitor.check()["safe"])
        self.assertIsNone(monitor.check_if_due())
        state["apps"] = "GPU-4, 989005, foreign-fit, 700"
        time_state["now"] = 71.0
        with self.assertRaises(contracts.ComputeContentionError):
            monitor.check_if_due()
        self.assertEqual(monitor.last_status["competing_processes"][0]["pid"], 989005)


if __name__ == "__main__":
    unittest.main()
