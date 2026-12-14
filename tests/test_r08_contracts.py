from __future__ import annotations

import ast
import hashlib
import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r08 import contracts
from whatsllm.experiments.r08.contracts import (
    BACKBONE_ORDER,
    BACKBONE_SPECS,
    F3_DIAGNOSTICS_SHA256,
    LABELS,
    ContentionMonitor,
    ComputeContentionError,
    check_gpu_safety,
    load_f3_cache_audit,
    load_frozen_registry,
    load_validated_json,
    load_validated_npz,
    reconstruct_from_nine_slices,
    select_authorized_device,
    slice_backbone_all_blocks,
    slice_backbone_block,
    validate_artifact_path,
    validate_manifest_entries,
    verify_and_load_frozen_cache,
    verify_split_and_admission,
    write_atomic_json,
    write_atomic_npz,
    write_atomic_parquet,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _empty_source_frame() -> pd.DataFrame:
    return pd.DataFrame({"id": pd.Series(dtype=str), "prompt_id": pd.Series(dtype=str), "model": pd.Series(dtype=str)})


def _one_row_reference() -> dict[str, pd.DataFrame]:
    return {
        "dev": pd.DataFrame(
            {
                "id": ["dev-001"],
                "prompt_id": ["prompt-dev-1"],
                "model": [LABELS[0]],
                "r06_dev_fold": [0],
                "source_group": ["official"],
            }
        ),
        "p1": _empty_source_frame(),
        "p2": _empty_source_frame(),
    }


def _three_source_reference() -> dict[str, pd.DataFrame]:
    reference = _one_row_reference()
    reference["p1"] = pd.DataFrame(
        {
            "id": ["p1-001"],
            "prompt_id": ["prompt-p1-1"],
            "prompt_key": ["p1::prompt-p1-1"],
            "model": [LABELS[1]],
            "source_group": ["p1"],
        }
    )
    reference["p2"] = pd.DataFrame(
        {
            "id": ["p2-001"],
            "prompt_id": ["prompt-p2-1"],
            "prompt_key": ["p2::prompt-p2-1"],
            "model": [LABELS[2]],
            "source_group": ["p2"],
        }
    )
    return reference


def _row_index() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["dev-001"],
            "prompt_key": ["dev::prompt-dev-1"],
            "model": [LABELS[0]],
            "source_group": ["official"],
        }
    )


def _enriched_row_index() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["dev-001"],
            "prompt_id": ["prompt-dev-1"],
            "label": [LABELS[0]],
            "source": ["official"],
            "fold": [0],
        }
    )


class CacheFixture:
    def __init__(self, root: Path):
        self.root = root
        self.cache = root / "runs/NTL-R07/frozen_embeddings_v2"
        self.cache.mkdir(parents=True)
        self.row_path = self.cache / "row_index.parquet"
        self.row = _row_index()
        self.row.to_parquet(self.row_path, index=False)
        self.arrays: dict[str, np.ndarray] = {}
        for name in BACKBONE_ORDER:
            width = int(BACKBONE_SPECS[name]["width"])
            values = np.arange(width, dtype=np.float32).reshape(1, width)
            self.arrays[name] = values
            np.save(self.cache / f"{name}.npy", values, allow_pickle=False)

    def refresh_audit(self) -> dict[str, str]:
        entries = {"row_index.parquet": _file_sha(self.row_path)}
        entries.update({f"{name}.npy": _file_sha(self.cache / f"{name}.npy") for name in BACKBONE_ORDER})
        return entries

    def load(self, **kwargs):
        return verify_and_load_frozen_cache(
            self.cache,
            project_root=self.root,
            expected_audit=self.refresh_audit(),
            expected_row_count=1,
            reference_data=_one_row_reference(),
            **kwargs,
        )


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gpu_queries(*, memory: int = 448, app_memory: int = 426, pid: int = 93122) -> dict[str, str]:
    return {
        "--query-gpu=index,memory.used,utilization.gpu": f"4, {memory}, 0\n",
        "--query-gpu=index,uuid": "4, GPU-UUID-4\n",
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory": (
            f"GPU-UUID-4, {pid}, nvidia-host-stub, {app_memory}\n"
        ),
    }


class FrozenRegistryTests(unittest.TestCase):
    def test_registry_and_diagnostics_are_frozen_and_digest_checked(self):
        registry, registry_sha = load_frozen_registry(project_root=PROJECT_ROOT)
        self.assertEqual(registry["schema_version"], "ntl_r08_registry_v1")
        self.assertEqual(registry["scope_tag"], "LOCAL_RESEARCH_ONLY")
        self.assertEqual(registry["submission_clearance"], "NOT_SUBMISSION_CLEARED")
        self.assertEqual(registry["backbone_order"], BACKBONE_ORDER)
        self.assertIsInstance(registry, dict)
        self.assertEqual(registry_sha, _file_sha(PROJECT_ROOT / "research/NTL-R08/EXPERIMENT_REGISTRY.json"))
        with self.assertRaises(TypeError):
            registry["scope_tag"] = "changed"

        audit = load_f3_cache_audit(project_root=PROJECT_ROOT)
        self.assertEqual(len(audit), 5)
        self.assertEqual(audit["row_index.parquet"], "849cd8a1e8ac0fefa421b2647f05aadccdec551994f9d873d9c2b1a73fd9f4c3")
        self.assertEqual(audit["modernbert-large.npy"], "0ba22191d2daf86dac5d848bc138df3bfffd4df6e1715916feca76baeb803c2d")
        self.assertEqual(
            _file_sha(PROJECT_ROOT / "research/NTL-R08/f3_layer_diagnostics.json"),
            F3_DIAGNOSTICS_SHA256,
        )

    def test_real_split_and_admission_lineage(self):
        verified = verify_split_and_admission(PROJECT_ROOT)
        self.assertEqual({name: len(frame) for name, frame in verified.items()}, {"dev": 900, "p1": 2466, "p2": 767})
        self.assertEqual(set(verified["dev"]["r06_dev_fold"].unique()), {0, 1, 2, 3, 4})
        self.assertTrue(verified["dev"]["model"].isin(LABELS).all())
        self.assertTrue(verified["p1"]["model"].isin(LABELS).all())
        self.assertTrue(verified["p2"]["model"].isin(LABELS).all())

    def test_f3_loader_rejects_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "research/NTL-R08/f3_layer_diagnostics.json"
            path.parent.mkdir(parents=True)
            path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_f3_cache_audit(path, project_root=root)


class SliceContractTests(unittest.TestCase):
    def test_all_backbones_reconstruct_bitwise_from_nine_slices(self):
        rng = np.random.default_rng(20261207)
        for backbone in BACKBONE_ORDER:
            with self.subTest(backbone=backbone):
                width = int(BACKBONE_SPECS[backbone]["width"])
                array = rng.standard_normal((3, width)).astype(np.float32)
                blocks = slice_backbone_all_blocks(array, backbone)
                self.assertEqual(len(blocks), 9)
                for depth_idx in range(3):
                    for pool_idx in range(3):
                        block = slice_backbone_block(array, backbone, depth_idx, pool_idx)
                        self.assertTrue(np.shares_memory(block, array))
                        self.assertTrue(np.array_equal(block, blocks[(depth_idx, pool_idx)]))
                rebuilt = reconstruct_from_nine_slices(blocks, backbone)
                self.assertTrue(np.array_equal(rebuilt, array))


class FrozenCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.fixture = CacheFixture(self.root)

    def tearDown(self):
        self.temporary.cleanup()

    def test_synthetic_cache_loads_with_exact_rows_and_digests(self):
        original_bytes = self.fixture.row_path.read_bytes()
        self.assertEqual(list(pd.read_parquet(self.fixture.row_path).columns), ["id", "prompt_key", "model", "source_group"])
        result = self.fixture.load()
        self.assertEqual(result["row_index"].shape[0], 1)
        self.assertEqual(list(result["row_index"].columns), ["id", "prompt_key", "model", "source_group", "prompt_id", "fold", "row_pool"])
        self.assertEqual(result["row_index"].loc[0, "prompt_id"], "prompt-dev-1")
        self.assertEqual(int(result["row_index"].loc[0, "fold"]), 0)
        self.assertEqual(result["row_index"].loc[0, "row_pool"], "official_dev")
        self.assertEqual(self.fixture.row_path.read_bytes(), original_bytes)
        self.assertEqual(set(result["arrays"]), set(BACKBONE_ORDER))
        self.assertEqual(set(result["sha256"]), {"row_index.parquet", *(f"{name}.npy" for name in BACKBONE_ORDER)})
        for name, values in result["arrays"].items():
            self.assertEqual(values.dtype, np.float32)
            self.assertEqual(values.shape, (1, int(BACKBONE_SPECS[name]["width"])))

    def test_read_only_mmap_uses_validated_cache_handle(self):
        result = self.fixture.load(mmap_mode="r", backbones=(BACKBONE_ORDER[0],))
        values = result["arrays"][BACKBONE_ORDER[0]]
        self.assertFalse(values.flags.writeable)
        self.assertTrue(np.array_equal(values, self.fixture.arrays[BACKBONE_ORDER[0]]))

    def test_duplicate_cache_ids_fail_closed(self):
        duplicate = pd.concat([self.fixture.row, self.fixture.row], ignore_index=True)
        duplicate.to_parquet(self.fixture.row_path, index=False)
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            self.fixture.load()

    def test_misaligned_identity_fields_fail_closed(self):
        mutations = {
            "id": "dev-other",
            "prompt_key": "dev::prompt-other",
            "model": LABELS[1],
            "source_group": "p1",
        }
        baseline = _row_index()
        for column, value in mutations.items():
            with self.subTest(column=column):
                baseline.to_parquet(self.fixture.row_path, index=False)
                changed = baseline.copy()
                changed.loc[0, column] = value
                changed.to_parquet(self.fixture.row_path, index=False)
                with self.assertRaises(ValueError):
                    self.fixture.load()

    def test_enriched_synthetic_row_index_is_also_accepted(self):
        enriched = _enriched_row_index()
        enriched.to_parquet(self.fixture.row_path, index=False)
        result = self.fixture.load()
        row = result["row_index"].iloc[0]
        self.assertEqual(row["prompt_id"], "prompt-dev-1")
        self.assertEqual(int(row["fold"]), 0)
        self.assertEqual(row["row_pool"], "official_dev")

    def test_real_schema_enriches_all_source_pools_without_reordering(self):
        row_index = pd.DataFrame(
            {
                "id": ["p2-001", "dev-001", "p1-001"],
                "prompt_key": ["p2::prompt-p2-1", "dev::prompt-dev-1", "p1::prompt-p1-1"],
                "model": [LABELS[2], LABELS[0], LABELS[1]],
                "source_group": ["p2", "official", "p1"],
            }
        )
        row_index.to_parquet(self.fixture.row_path, index=False)
        for name, values in self.fixture.arrays.items():
            expanded = np.repeat(values, 3, axis=0)
            np.save(self.fixture.cache / f"{name}.npy", expanded, allow_pickle=False)
        result = verify_and_load_frozen_cache(
            self.fixture.cache,
            project_root=self.root,
            expected_audit=self.fixture.refresh_audit(),
            backbones=(BACKBONE_ORDER[0],),
            expected_row_count=3,
            reference_data=_three_source_reference(),
        )
        enriched = result["row_index"]
        self.assertEqual(enriched["id"].tolist(), ["p2-001", "dev-001", "p1-001"])
        self.assertEqual(enriched["prompt_id"].tolist(), ["prompt-p2-1", "prompt-dev-1", "prompt-p1-1"])
        self.assertEqual(enriched["fold"].astype(int).tolist(), [-1, 0, -1])
        self.assertEqual(enriched["row_pool"].tolist(), ["P2", "official_dev", "P1"])

    def test_wrong_shape_fails_closed(self):
        name = BACKBONE_ORDER[0]
        np.save(self.fixture.cache / f"{name}.npy", np.zeros((1, 4), dtype=np.float32), allow_pickle=False)
        with self.assertRaisesRegex(ValueError, "shape mismatch"):
            self.fixture.load()

    def test_non_fp32_dtype_fails_closed(self):
        name = BACKBONE_ORDER[0]
        np.save(
            self.fixture.cache / f"{name}.npy",
            np.zeros((1, int(BACKBONE_SPECS[name]["width"])), dtype=np.float16),
            allow_pickle=False,
        )
        with self.assertRaisesRegex(ValueError, "dtype must be float32"):
            self.fixture.load()

    def test_nonfinite_values_fail_closed(self):
        name = BACKBONE_ORDER[0]
        for value in (np.nan, np.inf):
            with self.subTest(value=value):
                array = np.zeros((1, int(BACKBONE_SPECS[name]["width"])), dtype=np.float32)
                array[0, 0] = value
                np.save(self.fixture.cache / f"{name}.npy", array, allow_pickle=False)
                with self.assertRaisesRegex(ValueError, "NaN or Inf"):
                    self.fixture.load()

    def test_expected_manifest_sha_mismatch_fails_closed(self):
        audit = self.fixture.refresh_audit()
        audit[f"{BACKBONE_ORDER[0]}.npy"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            verify_and_load_frozen_cache(
                self.fixture.cache,
                project_root=self.root,
                expected_audit=audit,
                expected_row_count=1,
                reference_data=_one_row_reference(),
            )


class PathGuardTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cache = self.root / "runs/NTL-R07/frozen_embeddings_v2"
        self.cache.mkdir(parents=True)
        self.r08 = self.root / "runs/NTL-R08"
        self.r08.mkdir(parents=True)

    def tearDown(self):
        self.temporary.cleanup()

    def _assert_no_content_access(self, action):
        counters = {"open": 0, "os_open": 0, "sha256": 0}
        real_open = open
        real_os_open = os.open
        real_sha256 = hashlib.sha256

        def spy_open(*args, **kwargs):
            counters["open"] += 1
            return real_open(*args, **kwargs)

        def spy_os_open(*args, **kwargs):
            counters["os_open"] += 1
            return real_os_open(*args, **kwargs)

        def spy_sha256(*args, **kwargs):
            counters["sha256"] += 1
            return real_sha256(*args, **kwargs)

        with (
            mock.patch("builtins.open", side_effect=spy_open),
            mock.patch.object(contracts.os, "open", side_effect=spy_os_open),
            mock.patch.object(contracts.hashlib, "sha256", side_effect=spy_sha256),
        ):
            with self.assertRaises(ValueError):
                action()
        self.assertEqual(counters, {"open": 0, "os_open": 0, "sha256": 0})

    def test_supported_suffix_outside_allowed_root_rejected_before_open_or_hash(self):
        outside = self.root / "outside.parquet"
        outside.write_bytes(b"fixture")
        self._assert_no_content_access(
            lambda: contracts.hash_and_read_bytes(
                outside, "row_index_parquet", project_root=self.root
            )
        )

    def test_forbidden_suffixes_inside_allowed_root_rejected_before_open_or_hash(self):
        for suffix in (".pkl", ".pt", ".csv"):
            with self.subTest(suffix=suffix):
                path = self.r08 / f"artifact{suffix}"
                path.write_bytes(b"fixture")
                self._assert_no_content_access(
                    lambda path=path: contracts.hash_and_read_bytes(
                        path, "r08_fit_npz", project_root=self.root
                    )
                )

    def test_protected_names_rejected_before_open_or_hash(self):
        protected = (
            self.root / "reproduction/data/official/train.csv",
            self.r08 / "holdout-result.json",
            self.r08 / "lockbox-result.json",
            self.r08 / "anyrouter-result.json",
            self.r08 / "quarantine-result.json",
        )
        for path in protected:
            with self.subTest(path=path.name):
                self._assert_no_content_access(
                    lambda path=path: contracts.hash_and_read_bytes(
                        path, "r08_report_json", project_root=self.root
                    )
                )

    def test_symlink_and_parent_traversal_rejected_before_open_or_hash(self):
        outside = self.root / "outside.npy"
        outside.write_bytes(b"fixture")
        link = self.cache / "escape.npy"
        link.symlink_to(outside)
        self._assert_no_content_access(
            lambda: contracts.hash_and_read_bytes(
                link, "frozen_cache_npy", project_root=self.root
            )
        )
        traversal = self.cache / ".." / "escape.npy"
        self._assert_no_content_access(
            lambda: contracts.hash_and_read_bytes(
                traversal, "frozen_cache_npy", project_root=self.root
            )
        )

    def test_manifest_validates_all_entries_before_any_content_open(self):
        valid = self.cache / "valid.npy"
        valid.write_bytes(b"fixture")
        manifest = {
            "files": [
                {"name": "cache", "role": "frozen_cache_npy", "path": str(valid)},
                {"name": "escape", "role": "frozen_cache_npy", "path": "../../outside.npy"},
            ]
        }
        self._assert_no_content_access(
            lambda: validate_manifest_entries(
                manifest,
                project_root=self.root,
                role_map={},
            )
        )

    def test_directories_and_unknown_roles_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown artifact role"):
            validate_artifact_path(self.cache / "file.npy", "unknown", project_root=self.root)
        directory_target = self.cache / "folder.npy"
        directory_target.mkdir()
        with self.assertRaisesRegex(ValueError, "regular file"):
            validate_artifact_path(directory_target, "frozen_cache_npy", project_root=self.root)


class SafeIoTests(unittest.TestCase):
    def test_atomic_json_npz_and_parquet_round_trip_with_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs/NTL-R08"
            runs.mkdir(parents=True)
            json_path = runs / "manifest.json"
            json_digest = write_atomic_json(
                json_path, {"scope": "LOCAL_RESEARCH_ONLY"}, "r08_manifest_json", project_root=root
            )
            self.assertEqual(json_digest, _file_sha(json_path))
            self.assertEqual(
                load_validated_json(json_path, "r08_manifest_json", project_root=root),
                {"scope": "LOCAL_RESEARCH_ONLY"},
            )

            npz_path = runs / "fit.npz"
            npz_digest = write_atomic_npz(
                npz_path,
                {"weights": np.array([1.0, 2.0], dtype=np.float32)},
                "r08_fit_npz",
                project_root=root,
            )
            self.assertEqual(npz_digest, _file_sha(npz_path))
            self.assertTrue(np.array_equal(load_validated_npz(npz_path, "r08_fit_npz", project_root=root)["weights"], [1, 2]))

            parquet_path = runs / "oof.parquet"
            parquet_digest = write_atomic_parquet(
                parquet_path,
                pd.DataFrame({"id": ["a"], "label": [LABELS[0]]}),
                "r08_oof_parquet",
                project_root=root,
            )
            self.assertEqual(parquet_digest, _file_sha(parquet_path))

    def test_atomic_writers_create_validated_leaf_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "runs/NTL-R08").mkdir(parents=True)
            attempt = root / "runs/NTL-R08/attempt-001"
            json_path = attempt / "manifest/config.json"
            npz_path = attempt / "fit/weights.npz"
            parquet_path = attempt / "oof/fold-0.parquet"

            write_atomic_json(json_path, {"ok": True}, "r08_manifest_json", project_root=root)
            write_atomic_npz(
                npz_path,
                {"weights": np.array([1.0], dtype=np.float32)},
                "r08_fit_npz",
                project_root=root,
            )
            write_atomic_parquet(
                parquet_path,
                pd.DataFrame({"id": ["a"]}),
                "r08_oof_parquet",
                project_root=root,
            )
            self.assertTrue(json_path.is_file())
            self.assertTrue(npz_path.is_file())
            self.assertTrue(parquet_path.is_file())

    def test_invalid_write_paths_fail_before_directory_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "runs/NTL-R08").mkdir(parents=True)
            outside = root / "outside/new-leaf/report.json"
            with self.assertRaises(ValueError):
                write_atomic_json(outside, {"x": 1}, "r08_report_json", project_root=root)
            self.assertFalse(outside.parent.exists())

            bad_suffix = root / "runs/NTL-R08/new-leaf/manifest.csv"
            with self.assertRaises(ValueError):
                write_atomic_json(bad_suffix, {"x": 1}, "r08_manifest_json", project_root=root)
            self.assertFalse(bad_suffix.parent.exists())

            traversal = root / "runs/NTL-R08/new-leaf/../escaped/manifest.json"
            with self.assertRaises(ValueError):
                write_atomic_json(traversal, {"x": 1}, "r08_manifest_json", project_root=root)
            self.assertFalse((root / "runs/NTL-R08/new-leaf").exists())

            external = root / "external"
            external.mkdir()
            link = root / "runs/NTL-R08/escape"
            link.symlink_to(external)
            escaped = link / "new-leaf/report.json"
            with self.assertRaises(ValueError):
                write_atomic_json(escaped, {"x": 1}, "r08_report_json", project_root=root)
            self.assertFalse((external / "new-leaf").exists())

    def test_contract_source_contains_no_delete_calls(self):
        source = Path(contracts.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden_attributes = {"unlink", "rmtree", "remove"}
        calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr.casefold() in forbidden_attributes
        ]
        self.assertEqual(calls, [])
        self.assertNotRegex(source, re.compile(r"\b(?:os\.)?(?:unlink|rmtree|remove)\s*\("))


class ComputeSafetyTests(unittest.TestCase):
    def test_idle_gpu_with_stub_is_safe_and_selectable(self):
        queries = _gpu_queries()
        status = check_gpu_safety(4, query_fn=queries)
        self.assertTrue(status["safe"])
        self.assertEqual(status["memory_used_mib"], 448)
        self.assertEqual(status["competing_processes"], [])
        with mock.patch.object(contracts, "_cuda_available", return_value=True), mock.patch.object(
            contracts, "_set_cpu_thread_limits"
        ):
            selected = select_authorized_device(4, query_fn=queries)
        self.assertEqual(selected["device"], "cuda:0")
        self.assertEqual(selected["physical_gpu"], 4)
        self.assertEqual(selected["cuda_visible_devices"], "4")

    def test_missing_uuid_mapping_and_non_authorized_gpu_fail_closed(self):
        missing_uuid = _gpu_queries()
        missing_uuid["--query-gpu=index,uuid"] = ""
        self.assertFalse(check_gpu_safety(4, query_fn=missing_uuid)["safe"])
        with mock.patch.object(contracts, "_set_cpu_thread_limits"):
            selected = select_authorized_device(2, query_fn=_gpu_queries())
        self.assertEqual(selected["device"], "cpu")
        self.assertIsNone(selected["physical_gpu"])

    def test_competing_process_and_total_memory_cause_cpu_fallback(self):
        scenarios = (
            _gpu_queries(memory=800, app_memory=600),
            _gpu_queries(memory=2500, app_memory=426),
        )
        for queries in scenarios:
            with self.subTest(memory=queries["--query-gpu=index,memory.used,utilization.gpu"]):
                status = check_gpu_safety(4, query_fn=queries)
                self.assertFalse(status["safe"])
                selected = select_authorized_device(4, query_fn=queries, fallback_cpu_threads=32)
                self.assertEqual(selected["device"], "cpu")
                self.assertIsNone(selected["physical_gpu"])
                self.assertLessEqual(selected["cpu_threads"], 16)
                self.assertEqual(selected["threadpool_limit_state"]["requested_threads"], 16)
                for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    self.assertLessEqual(int(os.environ[name]), 16)

    def test_runtime_threadpoolctl_limit_is_applied_and_reported(self):
        fake_torch = types.SimpleNamespace(set_num_threads=mock.Mock())
        fake_threadpoolctl = types.SimpleNamespace(
            threadpool_limits=mock.Mock(return_value=object()),
            threadpool_info=mock.Mock(return_value=[{"user_api": "blas", "internal_api": "openblas", "num_threads": 7}]),
        )
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "threadpoolctl": fake_threadpoolctl}):
            state = contracts._set_cpu_thread_limits(7)
        fake_torch.set_num_threads.assert_called_once_with(7)
        fake_threadpoolctl.threadpool_limits.assert_called_once_with(limits=7)
        self.assertTrue(state["threadpoolctl_available"])
        self.assertTrue(state["threadpool_limits_applied"])
        self.assertEqual(state["threadpoolctl_pools"][0]["num_threads"], 7)

    def test_threadpoolctl_unavailable_is_reported_without_failing(self):
        fake_torch = types.SimpleNamespace(set_num_threads=mock.Mock())
        with mock.patch.dict(sys.modules, {"torch": fake_torch, "threadpoolctl": None}):
            state = contracts._set_cpu_thread_limits(12)
        self.assertFalse(state["threadpoolctl_available"])
        self.assertFalse(state["threadpool_limits_applied"])
        self.assertIn("unavailable", state["threadpoolctl_error"])

    def test_monitor_raises_when_competing_process_arrives(self):
        current = {"queries": _gpu_queries()}
        monitor = ContentionMonitor(4, query_fn=lambda args: current["queries"][next(x for x in args if x.startswith("--query-"))])
        self.assertTrue(monitor.check()["safe"])
        current["queries"] = _gpu_queries(memory=900, app_memory=600)
        with self.assertRaises(ComputeContentionError):
            monitor.fit_boundary()


if __name__ == "__main__":
    unittest.main()
