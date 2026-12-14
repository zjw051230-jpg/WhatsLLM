"""Local tests for NTL-R10 frozen foundation contracts."""

from __future__ import annotations

import ast
import hashlib
import io
import inspect
import json
import os
import pathlib
import unittest
from typing import Any, Sequence
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r10 import contracts as r10


PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]


class R10FrozenConstantsTests(unittest.TestCase):
    def test_local_r08_cache_audit_hashes_match_registry(self) -> None:
        diagnostic_path = PROJECT_ROOT / "research/NTL-R08/f3_layer_diagnostics.json"
        registry_path = PROJECT_ROOT / "research/NTL-R10/EXPERIMENT_REGISTRY.json"
        raw = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        audit = raw.get("cache_audit", raw)
        cache = registry["cache"]

        actual_hashes = {
            "row_index_sha256": audit["row_index_sha256"],
            **{
                name: audit["backbones"][name]["sha256"]
                for name in r10.BACKBONE_ORDER
            },
        }
        expected_hashes = {
            "row_index_sha256": cache["row_index_sha256"],
            **{
                name: cache["backbones"][name]["sha256"]
                for name in r10.BACKBONE_ORDER
            },
        }
        self.assertEqual(len(actual_hashes), 5)
        self.assertEqual(actual_hashes, expected_hashes)

    def test_frozen_memo_registry_groups_families_edges_and_partition(self) -> None:
        freeze = r10.verify_r10_freeze(PROJECT_ROOT)
        self.assertEqual(freeze["memo_sha256"], r10.R10_DESIGN_MEMO_SHA256)
        self.assertEqual(freeze["registry_sha256"], r10.R10_EXPERIMENT_REGISTRY_SHA256)
        self.assertEqual((freeze["base_config_count"], freeze["output_count"]), (18, 32))
        self.assertEqual(freeze["primary_output"], "R10-H02_cond")
        self.assertEqual(freeze["primary_alpha"], 0.5)
        self.assertEqual(
            r10.GROUP_MAP["G0"],
            (
                "claude-fable-5",
                "claude-opus-4-6",
                "claude-opus-4-8",
                "claude-opus-5",
                "claude-sonnet-5",
                "glm-5.3",
                "glm-5.3-flash",
            ),
        )
        self.assertEqual(tuple(map(len, r10.GROUP_INDICES.values())), (7, 4, 7))
        self.assertEqual(
            tuple(r10.FAMILY_INDICES),
            ("anthropic", "google", "zai", "openai", "moonshot", "alibaba"),
        )
        self.assertEqual(r10.FAMILY_MAP["qwen3.8-max"], "alibaba")
        self.assertEqual(r10.GROUP_FAMILY_UNION["G0"], ("anthropic", "zai"))
        self.assertEqual(r10.GROUP_FAMILY_UNION["G1"], ("google",))
        self.assertEqual(r10.GROUP_FAMILY_UNION["G2"], ("openai", "moonshot", "alibaba"))
        self.assertEqual(r10.GROUP_PRIORS, (7 / 18, 4 / 18, 7 / 18))
        self.assertEqual(
            tuple(r10.FAMILY_PRIORS.values()),
            (5 / 18, 4 / 18, 2 / 18, 5 / 18, 1 / 18, 1 / 18),
        )
        self.assertEqual(r10.H04_PARTITION, ((8, 9, 6, 16, 1, 10, 13), (4, 11, 0, 7), (2, 15, 3, 12, 17, 14, 5)))
        self.assertEqual(len(r10.PAIR_EDGES), 48)
        self.assertTrue(all(left < right for left, right in r10.PAIR_EDGES))
        self.assertEqual(
            tuple(sum(left in group and right in group for left, right in r10.PAIR_EDGES) for group in r10.GROUP_INDICES.values()),
            (21, 6, 21),
        )

    def test_h03_family_and_main_group_conditional_masses(self) -> None:
        rng = np.random.Generator(np.random.PCG64(2031))
        anchor = rng.random((11, 18))
        anchor /= anchor.sum(axis=1, keepdims=True)
        private = rng.random((11, 18))
        private /= private.sum(axis=1, keepdims=True)
        family_conditional = r10.conditional_mass_blend(
            anchor, private, r10.FAMILY_INDICES, alpha=0.5
        )
        mass = r10.verify_group_family_relation(family_conditional)
        np.testing.assert_allclose(
            mass["family_mass"],
            r10.aggregate_probabilities(anchor, r10.FAMILY_INDICES),
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            mass["group_mass"],
            r10.aggregate_probabilities(anchor, r10.GROUP_INDICES),
            atol=1e-12,
            rtol=0,
        )
        np.testing.assert_allclose(
            r10.conditional_mass_blend(anchor, private, r10.GROUP_INDICES, alpha=0.0),
            anchor,
            atol=1e-12,
            rtol=0,
        )

    def test_d2_weights_are_unit_sum_equal_class_and_two_to_one(self) -> None:
        labels = np.tile(np.asarray(r10.CANONICAL_LABELS, dtype=object), 3)
        sources = np.repeat(np.asarray(["official", "p1", "p2"], dtype=object), 18)
        weights = r10.compute_d2_class_weights(labels, sources)
        self.assertAlmostEqual(float(weights.sum()), 1.0, places=14)
        for label in r10.CANONICAL_LABELS:
            selected = labels == label
            self.assertAlmostEqual(float(weights[selected].sum()), 1 / 18, places=14)
            official = selected & (sources == "official")
            external = selected & (sources != "official")
            self.assertAlmostEqual(float(weights[official].sum() / weights[selected].sum()), 2 / 3, places=14)
            self.assertAlmostEqual(float(weights[external].sum() / weights[selected].sum()), 1 / 3, places=14)
        self.assertFalse(weights.flags.writeable)

    def test_verified_dev_and_d2_admission_counts(self) -> None:
        frames = r10.verify_split_and_admission_r10(PROJECT_ROOT)
        self.assertEqual(len(frames["dev"]), 900)
        self.assertEqual(frames["dev"]["prompt_id"].nunique(), 50)
        self.assertEqual(len(frames["p1"]), 2466)
        self.assertEqual(frames["p1"]["prompt_id"].nunique(), 137)
        self.assertEqual(len(frames["p2"]), 767)
        self.assertEqual(frames["p2"]["prompt_id"].nunique(), 69)
        fit = pd.concat(
            [
                frames["dev"].loc[frames["dev"]["fold"].ne(0)],
                frames["p1"],
                frames["p2"],
            ],
            ignore_index=True,
        )
        self.assertEqual(len(fit), 3953)
        weights = r10.compute_d2_class_weights(fit["label"], fit["source_group"])
        for label in r10.CANONICAL_LABELS:
            rows = fit["label"].astype(str).to_numpy() == label
            per_class = float(weights[rows].sum())
            self.assertAlmostEqual(per_class, 1 / 18, places=12)
            group = fit["source_group"].astype(str).to_numpy()[rows]
            self.assertAlmostEqual(float(weights[rows][group == "official"].sum() / per_class), 2 / 3, places=12)
            self.assertAlmostEqual(float(weights[rows][group != "official"].sum() / per_class), 1 / 3, places=12)

    def test_exclusion_codes_and_environment_binding(self) -> None:
        self.assertEqual(r10.exclusion_code((3,), scope="outer"), 3)
        self.assertEqual(r10.exclusion_code((4, 1), scope="inner"), 10)
        self.assertNotEqual(
            r10.carrier_cache_key(scope="outer", exclusion_folds=(0,), fit_id_sha256="a" * 64),
            r10.carrier_cache_key(scope="inner", exclusion_folds=(0, 1), fit_id_sha256="a" * 64),
        )
        captured = r10.capture_numerical_environment()
        expected_keys = {
            "python",
            "numpy",
            "scipy",
            "pandas",
            "scikit-learn",
            "torch",
            "pyarrow",
            "platform",
            "cpu_threads",
        }
        self.assertEqual(set(captured["environment"]), expected_keys)
        canonical = r10._canonical_json_bytes(captured["environment"])
        self.assertEqual(captured["sha256"], hashlib.sha256(canonical).hexdigest())
        self.assertEqual(captured["environment"]["cpu_threads"]["maximum"], 16)
        binding = r10.make_stage_binding(
            "carrier",
            inputs={"design": r10.R10_EXPERIMENT_REGISTRY_SHA256},
            exclusions=(1, 2),
            recipe="z296-v1",
            source_hashes={"cache": "b" * 64},
            backend="cpu",
            seed=20261207,
            numerical_environment=captured,
        )
        self.assertEqual(binding["numerical_environment_sha256"], captured["sha256"])
        self.assertEqual(binding["scope_tag"], "LOCAL_RESEARCH_ONLY")
        self.assertEqual(binding["submission_clearance"], "NOT_SUBMISSION_CLEARED")

    def test_numerical_environment_capture_preserves_active_two_thread_cap(self) -> None:
        import torch

        thread_variables = (
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
        previous_environment = {name: os.environ.get(name) for name in thread_variables}
        previous_torch_threads = int(torch.get_num_threads())
        try:
            r10.configure_cpu_threads(2)
            captured = r10.capture_numerical_environment()
            self.assertEqual(torch.get_num_threads(), 2)
            self.assertEqual(captured["environment"]["cpu_threads"]["torch"], 2)
            for name in thread_variables:
                self.assertEqual(captured["environment"]["cpu_threads"][name], "2")
        finally:
            torch.set_num_threads(previous_torch_threads)
            for name, value in previous_environment.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


class R10SafeArtifactTests(unittest.TestCase):
    def test_forbidden_and_traversal_paths_fail_before_open_or_hash(self) -> None:
        open_calls: list[Any] = []

        def open_spy(*args: Any, **kwargs: Any) -> Any:
            open_calls.append((args, kwargs))
            raise AssertionError("protected path reached open")

        with mock.patch.object(pathlib.Path, "open", side_effect=open_spy), mock.patch(
            "builtins.open", side_effect=open_spy
        ), mock.patch.object(r10, "_sha256_file", side_effect=AssertionError("protected path was hashed")):
            for path in (
                "data/official/train.csv",
                "data/holdout/records.parquet",
                "data/curated/925-quarantine/records.parquet",
                "../outside/secrets.json",
            ):
                with self.subTest(path=path), self.assertRaises((PermissionError, ValueError)):
                    r10.load_validated_bytes(
                        path,
                        project_root=PROJECT_ROOT,
                        role="curated_parquet",
                    )
        self.assertEqual(open_calls, [])

    def test_project_relative_serialization_and_immutable_stamps(self) -> None:
        relative = r10.to_project_relative_posix(
            PROJECT_ROOT / "runs/NTL-R10/attempt-001/manifest.json",
            project_root=PROJECT_ROOT,
        )
        self.assertEqual(relative, "runs/NTL-R10/attempt-001/manifest.json")
        with self.assertRaises(ValueError):
            r10.to_project_relative_posix("../outside.json", project_root=PROJECT_ROOT)
        with self.assertRaises(ValueError):
            r10._assert_no_home_strings({"nested": ["/Users/example/private.json"]})

        captured: dict[str, Any] = {}

        def writer(path: pathlib.Path, payload: bytes) -> str:
            captured["path"] = path
            captured["payload"] = payload
            return hashlib.sha256(payload).hexdigest()

        with mock.patch.object(r10, "_exclusive_write", side_effect=writer):
            digest = r10.write_immutable_json(
                "research/NTL-R10/test-manifest.json",
                {"stage": "unit-test"},
                project_root=PROJECT_ROOT,
            )
        value = json.loads(captured["payload"].decode("utf-8"))
        self.assertEqual(value["scope_tag"], "LOCAL_RESEARCH_ONLY")
        self.assertEqual(value["submission_clearance"], "NOT_SUBMISSION_CLEARED")
        self.assertEqual(digest, hashlib.sha256(captured["payload"]).hexdigest())

        with mock.patch.object(r10, "_exclusive_write", side_effect=writer):
            r10.write_immutable_npz(
                "research/NTL-R10/test-arrays.npz",
                {"numeric": np.arange(4, dtype=np.float64)},
                project_root=PROJECT_ROOT,
            )
        with np.load(io.BytesIO(captured["payload"]), allow_pickle=False) as bundle:
            self.assertEqual(bundle["scope_tag"].item(), "LOCAL_RESEARCH_ONLY")
            np.testing.assert_array_equal(bundle["numeric"], np.arange(4, dtype=np.float64))


class R10ArchiveAndCacheTests(unittest.TestCase):
    def test_archived_anchor_replay_and_individual_member_matrices(self) -> None:
        replay = r10.load_archived_anchor_replay(PROJECT_ROOT)
        self.assertEqual(replay["status"], "R10_ARCHIVED_REPLAY_VERIFIED")
        self.assertEqual(replay["b8_members"].shape, (8, 900, 18))
        self.assertEqual(replay["q_C"].shape, (900, 18))
        self.assertEqual(replay["q_N"].shape, (900, 18))
        self.assertEqual(len(replay["dev_ids"]), 900)
        self.assertFalse(replay["b8_members"].flags.writeable)
        expected = {
            "ref_7g": 371,
            "ref_B8": 384,
            "ref_C9": 406,
            "r08_Row10_B8": 411,
            "r08_Row06_B8": 405,
        }
        for name, hits in expected.items():
            self.assertEqual(replay["metrics"][name]["exact_hits"], hits)
        self.assertAlmostEqual(replay["metrics"]["ref_C9"]["multi_class_log_loss"], 1.6987145069241831, places=12)
        self.assertAlmostEqual(replay["metrics"]["r08_Row10_B8"]["multi_class_log_loss"], 1.6304149365639862, places=12)

    def test_r07_cache_verifies_or_skips_only_when_local_cache_is_absent(self) -> None:
        paths = [
            "runs/NTL-R07/frozen_embeddings_v2/row_index.parquet",
            *[f"runs/NTL-R07/frozen_embeddings_v2/{name}.npy" for name in r10.BACKBONE_ORDER],
        ]
        checked = [
            r10.validate_artifact_path(
                path,
                project_root=PROJECT_ROOT,
                role="frozen_cache",
                must_exist=False,
            )
            for path in paths
        ]
        present = [path.is_file() for path in checked]
        if not any(present):
            self.skipTest("Local 1.6 GB R07 frozen embedding cache is absent")
        self.assertTrue(all(present), "A partial frozen cache must fail closed")
        loaded = r10.verify_and_load_r07_cache(PROJECT_ROOT)
        self.assertEqual(loaded["row_index_identity"].shape, (4133, 4))
        for name in r10.BACKBONE_ORDER:
            self.assertEqual(loaded["arrays"][name].shape[0], 4133)


class R10ComputeSafetyTests(unittest.TestCase):
    @staticmethod
    def _gpu_query(gpu_id: int, memory: int, app_rows: str) -> Any:
        uuid = f"GPU-{gpu_id}-fixture"

        def query(args: Sequence[str]) -> str:
            if args[0].startswith("--query-gpu=index,memory.used"):
                return f"{gpu_id}, {memory}, 1\n"
            if args[0].startswith("--query-gpu=index,uuid"):
                return f"{gpu_id}, {uuid}\n"
            if args[0].startswith("--query-compute-apps="):
                return app_rows.replace("GPU-UUID", uuid)
            raise AssertionError(args)

        return query

    def test_gpu_exclusions_optional_gate_and_deberta_prohibition(self) -> None:
        for gpu in (3, 6, 7):
            self.assertFalse(r10.check_gpu_safety(gpu, query_fn=lambda _args: "")["safe"])
        unauthorized = r10.check_gpu_safety(4, query_fn=self._gpu_query(4, 100, ""))
        self.assertFalse(unauthorized["safe"])
        backward = r10.check_gpu_safety(
            4,
            query_fn=self._gpu_query(4, 100, ""),
            authorized_gpu_ids=(4,),
            workload="deberta_backward",
        )
        self.assertFalse(backward["safe"])
        safe_optional = r10.check_gpu_safety(
            5,
            query_fn=self._gpu_query(5, 1999, ""),
            authorized_gpu_ids=(5,),
        )
        self.assertTrue(safe_optional["safe"])
        unsafe_memory = r10.check_gpu_safety(
            0,
            query_fn=self._gpu_query(0, 2000, ""),
            authorized_gpu_ids=(0,),
        )
        self.assertFalse(unsafe_memory["safe"])

    def test_contention_monitor_counts_own_pid_but_rejects_foreign_process(self) -> None:
        own = os.getpid()
        monitor = r10.ContentionMonitor(
            0,
            query_fn=self._gpu_query(0, 1800, f"GPU-UUID, {own}, python, 1700\n"),
            authorized_gpu_ids=(0,),
            own_pids=(own,),
            in_flight=True,
            interval_seconds=0,
        )
        status = monitor.fit_boundary()
        self.assertTrue(status["safe"])
        self.assertEqual(status["non_own_memory_mib"], 100)
        foreign = r10.ContentionMonitor(
            0,
            query_fn=self._gpu_query(0, 1800, f"GPU-UUID, {own + 1}, other, 500\n"),
            authorized_gpu_ids=(0,),
            own_pids=(own,),
            in_flight=True,
        )
        with self.assertRaises(r10.ComputeContentionError):
            foreign.fit_boundary()
        selected = r10.select_r10_device(allow_cuda=False, fallback_cpu_threads=16)
        self.assertEqual(selected["device"], "cpu")
        self.assertLessEqual(selected["cpu_threads"], 16)

    def test_malformed_compute_app_inventory_fails_closed(self) -> None:
        malformed_rows = (
            ("GPU-UUID, 123, python\n", "compute-apps row 1 has 3 columns"),
            ("GPU-UUID, 123, python, not-a-number\n", "non-numeric memory"),
            ("GPU-UUID, unknown, python, 100\n", "non-numeric compute-apps row 1 PID"),
        )
        for app_rows, expected_reason in malformed_rows:
            with self.subTest(app_rows=app_rows):
                status = r10.check_gpu_safety(
                    0,
                    query_fn=self._gpu_query(0, 100, app_rows),
                    authorized_gpu_ids=(0,),
                )
                self.assertFalse(status["safe"])
                self.assertEqual(status["status"], "OCCUPIED_UNSAFE")
                self.assertIn(expected_reason, status["reason"])


class _DeterministicFixturePCA:
    """Cheap orthonormal projection used only to exercise the strict fit wrapper."""

    def __init__(self, n_components: int, **_kwargs: Any) -> None:
        self.n_components = n_components

    def fit(self, values: np.ndarray) -> _DeterministicFixturePCA:
        self.mean_ = values.mean(axis=0, dtype=np.float64)
        self.components_ = np.zeros((self.n_components, values.shape[1]), dtype=np.float64)
        diagonal = min(self.n_components, values.shape[1])
        self.components_[np.arange(diagonal), np.arange(diagonal)] = 1.0
        return self


class R10CarrierIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.original_env = {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        }
        r10.configure_cpu_threads(2)

    @classmethod
    def tearDownClass(cls) -> None:
        for name, value in cls.original_env.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    @staticmethod
    def _train_fixture() -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = np.random.Generator(np.random.PCG64(20261212))
        source_groups: list[str] = []
        prompt_keys: list[str] = []
        ids: list[str] = []
        labels: list[str] = []
        for prompt_index in range(17):
            source = "official" if prompt_index < 6 else "p1"
            prefix = "dev" if source == "official" else "p1"
            for label in r10.CANONICAL_LABELS:
                source_groups.append(source)
                prompt_keys.append(f"{prefix}::prompt-{prompt_index:03d}")
                ids.append(f"{source}-{prompt_index:03d}-{len(labels) % 18:02d}")
                labels.append(label)
        n_rows = len(labels)
        matrices: dict[str, np.ndarray] = {}
        for name in r10.BACKBONE_ORDER:
            width = int(r10.BACKBONE_SPECS[name]["shape"][1])
            hidden = int(r10.BACKBONE_SPECS[name]["hidden"])
            values = np.zeros((n_rows, width), dtype=np.float32)
            for depth in range(3):
                for pool in range(3):
                    start = (depth * 3 + pool) * hidden
                    values[:, start : start + 6] = rng.normal(size=(n_rows, 6)).astype(np.float32)
            matrices[name] = values
        return (
            matrices,
            np.asarray(labels, dtype=object),
            np.asarray(prompt_keys, dtype=object),
            np.asarray(source_groups, dtype=object),
            np.asarray(ids, dtype=object),
        )

    @classmethod
    def _full_fold_fixture(
        cls,
    ) -> tuple[dict[str, Any], dict[str, pd.DataFrame], int, int]:
        matrices, labels, prompts, sources, ids = cls._train_fixture()
        official_rows = np.flatnonzero(sources == "official")
        p1_rows = np.flatnonzero(sources == "p1")
        heldout_rng = np.random.Generator(np.random.PCG64(88))
        heldout_labels = np.tile(np.asarray(r10.CANONICAL_LABELS, dtype=object), 2)
        heldout_prompt_keys = np.repeat(
            np.asarray(["dev::heldout-000", "dev::heldout-001"], dtype=object), 18
        )
        heldout_ids = np.asarray([f"heldout-{index:03d}" for index in range(36)], dtype=object)
        full_arrays: dict[str, np.ndarray] = {}
        for name, matrix in matrices.items():
            hidden = int(r10.BACKBONE_SPECS[name]["hidden"])
            values = np.zeros((36, matrix.shape[1]), dtype=np.float32)
            for depth in range(3):
                for pool in range(3):
                    start = (depth * 3 + pool) * hidden
                    values[:, start : start + 6] = heldout_rng.normal(size=(36, 6)).astype(np.float32)
            full_arrays[name] = np.concatenate((matrix[official_rows], values, matrix[p1_rows]), axis=0)

        official_frame = pd.DataFrame(
            {
                "id": ids[official_rows],
                "prompt_id": [value.split("::", 1)[1] for value in prompts[official_rows]],
                "label": labels[official_rows],
                "source_group": sources[official_rows],
                "prompt_key": prompts[official_rows],
                "fold": np.tile(np.repeat([0, 1, 2], 18), 2)[: len(official_rows)],
            }
        )
        heldout_frame = pd.DataFrame(
            {
                "id": heldout_ids,
                "prompt_id": [value.split("::", 1)[1] for value in heldout_prompt_keys],
                "label": heldout_labels,
                "source_group": "official",
                "prompt_key": heldout_prompt_keys,
                "fold": 4,
            }
        )
        p1_frame = pd.DataFrame(
            {
                "id": ids[p1_rows],
                "prompt_id": [value.split("::", 1)[1] for value in prompts[p1_rows]],
                "label": labels[p1_rows],
                "source_group": sources[p1_rows],
                "prompt_key": prompts[p1_rows],
                "fold": -1,
            }
        )
        dev = pd.concat([official_frame, heldout_frame], ignore_index=True)
        p2 = pd.DataFrame(columns=["id", "prompt_id", "label", "source_group", "prompt_key", "fold"])
        joined = pd.concat([dev, p1_frame, p2], ignore_index=True)
        identity = joined[["id", "prompt_id", "label", "source_group"]].copy()
        heldout_start = len(official_frame)
        heldout_stop = heldout_start + len(heldout_frame)
        return (
            {"row_index_identity": identity, "arrays": full_arrays},
            {"dev": dev, "p1": p1_frame, "p2": p2},
            heldout_start,
            heldout_stop,
        )

    def test_fit_never_receives_heldout_labels_or_features_and_is_bitwise_stable(self) -> None:
        signature = inspect.signature(r10.fit_shared_carrier)
        self.assertNotIn("y_heldout", signature.parameters)
        self.assertNotIn("heldout_labels", signature.parameters)
        cache, references, heldout_start, heldout_stop = self._full_fold_fixture()
        with mock.patch.object(r10, "PCA", _DeterministicFixturePCA):
            state_a, hash_a = r10.fit_fold_safe_carrier(
                cache, references, scope="outer", exclusion_folds=(4,)
            )
            original_labels = references["dev"].loc[
                heldout_start : heldout_stop - 1, "label"
            ].to_numpy(copy=True)
            perturbed_labels = np.roll(original_labels, 1)
            references["dev"].loc[heldout_start : heldout_stop - 1, "label"] = perturbed_labels
            cache["row_index_identity"].loc[
                heldout_start : heldout_stop - 1, "label"
            ] = perturbed_labels
            for name, values in cache["arrays"].items():
                rng = np.random.Generator(np.random.PCG64(991))
                values[heldout_start:heldout_stop] = rng.normal(
                    size=values[heldout_start:heldout_stop].shape
                ).astype(np.float32)
            state_b, hash_b = r10.fit_fold_safe_carrier(
                cache, references, scope="outer", exclusion_folds=(4,)
            )
        self.assertFalse(np.array_equal(original_labels, perturbed_labels))
        self.assertEqual(hash_a, hash_b)
        self.assertEqual(state_a.carrier_sha256, state_b.carrier_sha256)
        params_a = r10._carrier_parameter_arrays(state_a)
        params_b = r10._carrier_parameter_arrays(state_b)
        self.assertEqual(tuple(params_a), tuple(params_b))
        for name in params_a:
            np.testing.assert_array_equal(params_a[name], params_b[name])
        self.assertEqual(state_a.final_components.shape, (296, 1024))
        self.assertTrue(all(not values.flags.writeable for values in params_a.values()))
        self.assertEqual(state_a.scope_tag, "LOCAL_RESEARCH_ONLY")
        self.assertEqual(state_a.submission_clearance, "NOT_SUBMISSION_CLEARED")

    def test_single_passage_matches_shuffled_and_duplicated_batches_in_fp64_and_fp32(self) -> None:
        matrices, labels, prompts, sources, ids = self._train_fixture()
        heldout_rng = np.random.Generator(np.random.PCG64(129))
        heldout = {
            name: heldout_rng.normal(size=(2, matrix.shape[1])).astype(np.float32)
            for name, matrix in matrices.items()
        }
        with mock.patch.object(r10, "PCA", _DeterministicFixturePCA):
            state, _digest = r10.fit_shared_carrier(
                matrices, labels, prompts, sources, ids, scope="outer", exclusion_folds=(4,)
            )
        alone_rows = {name: values[0:1] for name, values in heldout.items()}
        batch_rows = {name: values[[1, 0, 0]] for name, values in heldout.items()}
        for dtype in (np.float64, np.float32):
            alone = state.transform(alone_rows, dtype=dtype)[0]
            batch = state.transform(batch_rows, dtype=dtype)
            np.testing.assert_allclose(alone, batch[1], atol=1e-6, rtol=0)
            np.testing.assert_allclose(batch[1], batch[2], atol=1e-6, rtol=0)


class R10StaticSafetyScanTests(unittest.TestCase):
    def test_sources_use_only_non_executable_array_loading_and_no_delete_apis(self) -> None:
        source_paths = (
            PROJECT_ROOT / "src/whatsllm/experiments/r10/__init__.py",
            PROJECT_ROOT / "src/whatsllm/experiments/r10/contracts.py",
            PROJECT_ROOT / "tests/test_r10_contracts.py",
        )
        forbidden_names = {"pick" + "le", "job" + "lib", "un" + "link", "rt" + "ree"}
        forbidden_calls = {"re" + "move", "un" + "link", "rt" + "ree"}
        for path in source_paths:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=path.name)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    imported = [item.name.split(".")[0] for item in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    self.assertTrue(forbidden_names.isdisjoint(imported), path.name)
                if isinstance(node, ast.Call):
                    func = node.func
                    if isinstance(func, ast.Attribute):
                        self.assertNotIn(func.attr, forbidden_calls, path.name)
                    elif isinstance(func, ast.Name):
                        self.assertNotIn(func.id, forbidden_calls, path.name)
                if isinstance(node, ast.keyword):
                    if node.arg is not None and node.arg.endswith("_" + "p" + "i" + "c" + "k" + "l" + "e"):
                        self.assertIsInstance(node.value, ast.Constant)
                        self.assertFalse(node.value.value)


if __name__ == "__main__":
    unittest.main()
