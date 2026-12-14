from __future__ import annotations

import unittest
import time
import json
import pathlib
import tempfile

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from whatsllm.experiments.r08 import contracts, mixer
from whatsllm.experiments.r08.bounded import (
    BoundedLinearOperatorTorch,
    BoundedScatter,
    _compute_scatter_moments,
    _ensure_bounded_artifact_dir,
    _persist_bounded_artifacts,
    _positive_eigenspace,
    build_complete_prompt_tensor,
    compute_heldout_geometry_ratios,
    fit_bounded_operator,
    fit_bounded_scatter,
    fit_track_n_operators,
    run_track_n_matrix,
)


def _scatter_fixture(seed: int = 104, *, n_official: int = 4, n_p1: int = 3):
    rng = np.random.default_rng(seed)
    n_prompts = n_official + n_p1
    class_effect = rng.normal(size=(18, 1024)) * 0.30
    prompt_effect = rng.normal(size=(n_prompts, 1024)) * 0.45
    values = np.empty((n_prompts, 18, 1024), dtype=np.float64)
    sources = ("official",) * n_official + ("p1",) * n_p1
    for p in range(n_prompts):
        noise = rng.normal(size=(18, 1024)) * 0.04
        source_shift = (0.25 if sources[p] == "official" else -0.20) * class_effect
        values[p] = prompt_effect[p] + class_effect + source_shift + noise
    keys = tuple(f"fit-{index}" for index in range(n_prompts))
    return _compute_scatter_moments(values, sources, eta_source=0.0, prompt_keys=keys)


def _raw_blocks_fixture(n_rows: int, *, block_width: int, seed: int):
    rng = np.random.default_rng(seed)
    result = {}
    row_signal = rng.normal(size=(n_rows, 1))
    class_signal = (np.arange(n_rows) % 18).astype(np.float64)[:, None]
    for backbone_index, backbone in enumerate(contracts.BACKBONE_ORDER):
        blocks = {}
        for depth in range(3):
            for pool in range(3):
                values = rng.normal(size=(n_rows, block_width)).astype(np.float64)
                values += row_signal * (0.06 + 0.01 * (depth + pool + backbone_index))
                values += class_signal * (np.linspace(-0.004, 0.004, block_width)[None, :])
                blocks[(depth, pool)] = values
        result[backbone] = blocks
    return result


def _metadata_for_prompts(prompt_roles: list[tuple[str, str]]):
    labels = []
    prompt_keys = []
    pools = []
    for key, role in prompt_roles:
        labels.extend(contracts.LABELS)
        prompt_keys.extend([key] * contracts.NUM_CLASSES)
        pools.extend([role] * contracts.NUM_CLASSES)
    return np.asarray(labels, dtype=object), np.asarray(prompt_keys, dtype=object), np.asarray(pools, dtype=object)


def _p2_invariance_fixture():
    prompt_roles = [(f"off-{p}", "official") for p in range(16)]
    prompt_roles += [("p1-0", "p1"), ("p2-0", "p2")]
    labels, prompt_keys, pools = _metadata_for_prompts(prompt_roles)
    raw = _raw_blocks_fixture(len(labels), block_width=30, seed=811)
    official_train = np.arange(0, 15 * 18, dtype=np.int64)
    validation = np.arange(15 * 18, 16 * 18, dtype=np.int64)
    p1 = np.arange(16 * 18, 17 * 18, dtype=np.int64)
    p2 = np.arange(17 * 18, 18 * 18, dtype=np.int64)
    excluded = validation.copy()
    changed = {name: {key: block.copy() for key, block in groups.items()} for name, groups in raw.items()}
    rng = np.random.default_rng(882)
    for blocks in changed.values():
        for matrix in blocks.values():
            matrix[p2] = rng.normal(loc=400.0, scale=90.0, size=matrix[p2].shape)
    return raw, changed, labels, prompt_keys, pools, official_train, p1, p2, excluded


def _carrier_and_scatter(raw, labels, prompt_keys, pools, official, p1, p2, excluded):
    carrier = mixer.fit_mixer_carrier(
        raw,
        official,
        p1,
        p2_indices=p2,
        excluded_fold_indices=excluded,
        row_pools=pools,
        prep_seed=20261219,
    )
    fit_rows = np.concatenate((official, p1))
    atoms = mixer.transform_mixer_atoms(carrier, raw, fit_rows)
    vectors = mixer.compose_uniform_carrier(atoms).astype(np.float64)
    local_pools = pools[fit_rows]
    local_official = np.flatnonzero(local_pools == "official")
    local_p1 = np.flatnonzero(local_pools == "p1")
    scatter = fit_bounded_scatter(
        vectors,
        labels[fit_rows],
        prompt_keys[fit_rows],
        local_pools,
        official_train_indices=local_official,
        p1_indices=local_p1,
    )
    return carrier, vectors, scatter


def _assert_carrier_equal(test: unittest.TestCase, left, right):
    test.assertEqual(left.backbones, right.backbones)
    test.assertEqual(left.prep_seed, right.prep_seed)
    np.testing.assert_array_equal(left.fit_row_indices, right.fit_row_indices)
    for name in left.backbones:
        a, b = left.per_backbone[name], right.per_backbone[name]
        np.testing.assert_array_equal(a.scaler.mean_, b.scaler.mean_)
        np.testing.assert_array_equal(a.scaler.scale_, b.scaler.scale_)
        np.testing.assert_array_equal(a.pca.mean_, b.pca.mean_)
        np.testing.assert_array_equal(a.pca.components_, b.pca.components_)
        for key in a.diff_scalers:
            np.testing.assert_array_equal(a.diff_scalers[key].mean_, b.diff_scalers[key].mean_)
            np.testing.assert_array_equal(a.diff_scalers[key].scale_, b.diff_scalers[key].scale_)


def _assert_operator_scatter_equal(test: unittest.TestCase, left, right):
    for name in ("mu", "P", "B", "W", "S", "M"):
        if name == "mu":
            left_value, right_value = left.mu, right.mu
        else:
            left_value, right_value = getattr(left.scatter, name), getattr(right.scatter, name)
        np.testing.assert_array_equal(left_value, right_value)
    np.testing.assert_array_equal(left.Q, right.Q)
    np.testing.assert_array_equal(left.U, right.U)
    np.testing.assert_array_equal(left.a, right.a)
    np.testing.assert_array_equal(left.A, right.A)


class R08BoundedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_torch_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.p2_fixture = _p2_invariance_fixture()
        raw, changed, labels, prompt_keys, pools, official, p1, p2, excluded = cls.p2_fixture
        with threadpool_limits(limits=1):
            cls.base_carrier, cls.base_vectors, cls.base_scatter = _carrier_and_scatter(
                raw, labels, prompt_keys, pools, official, p1, p2, excluded
            )
            changed_carrier, changed_vectors, changed_scatter = _carrier_and_scatter(
                changed, labels, prompt_keys, pools, official, p1, p2, excluded
            )
            helper = unittest.TestCase()
            _assert_carrier_equal(helper, cls.base_carrier, changed_carrier)
            np.testing.assert_array_equal(cls.base_vectors, changed_vectors)
            for name in ("mu", "P", "B", "W", "S", "M"):
                np.testing.assert_array_equal(
                    getattr(cls.base_scatter, name), getattr(changed_scatter, name)
                )
            cls.base_operators = fit_track_n_operators(cls.base_scatter, head_seed=20261219)
            changed_operators = fit_track_n_operators(changed_scatter, head_seed=20261219)
            for arm in cls.base_operators:
                _assert_operator_scatter_equal(helper, cls.base_operators[arm], changed_operators[arm])

        cls.scatter = _scatter_fixture()
        with threadpool_limits(limits=1):
            cls.operators = fit_track_n_operators(cls.scatter, head_seed=20261231)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_torch_threads)

    def test_p2_perturbation_leaves_carrier_scatter_and_operator_bitwise_unchanged(self):
        self.assertFalse(set(self.base_carrier.fit_row_indices) & set(self.p2_fixture[7]))
        self.assertEqual(self.base_scatter.prompt_tensor.shape[1:], (18, 1024))
        for arm in ("08", "10", "11", "12"):
            operator = self.base_operators[arm]
            self.assertEqual(operator.A.dtype, np.float64)
            self.assertTrue(np.isfinite(operator.A).all())

    def test_exact_operator_geometry_and_dual_channel_parity(self):
        operator = self.operators["12"]
        Q, U, A = operator.Q, operator.U, operator.A
        self.assertEqual(Q.dtype, np.float64)
        self.assertEqual(U.dtype, np.float64)
        self.assertLessEqual(np.linalg.norm(Q.T @ Q - np.eye(Q.shape[1])), 1e-12)
        self.assertLessEqual(np.linalg.norm(U.T @ U - np.eye(U.shape[1])), 1e-12)
        self.assertLessEqual(np.linalg.norm(Q.T @ U), 1e-12)
        self.assertLessEqual(np.linalg.norm(A @ Q - Q, ord=2), 1e-10)
        self.assertLessEqual(float(np.max(np.abs(A - A.T))), 1e-12)
        eigenvalues = np.linalg.eigvalsh(A)
        self.assertGreaterEqual(float(eigenvalues.min()), 0.25 - 1e-10)
        self.assertLessEqual(float(eigenvalues.max()), 1.0 + 1e-10)

        rng = np.random.default_rng(2026)
        x = rng.normal(size=(9, 1024)).astype(np.float64)
        np.testing.assert_allclose(operator.apply_numpy(x), operator.apply_numpy(x, dual_channel=False), rtol=0.0, atol=1e-12)
        torch_operator = BoundedLinearOperatorTorch(operator)
        x32 = torch.as_tensor(x.astype(np.float32))
        fp32_error = torch_operator.verify_parity(x32)
        self.assertLessEqual(fp32_error, 1e-6)
        self.assertLessEqual(
            float(torch.max(torch.abs(torch_operator(x32) - torch_operator.apply_matrix(x32)))),
            1e-6,
        )
        identity = BoundedLinearOperatorTorch(self.operators["08"])
        self.assertIs(identity(x32), x32)

    def test_matched_controls_use_frozen_whole_and_random_specs(self):
        identity = self.operators["08"]
        np.testing.assert_array_equal(identity.A, np.eye(1024, dtype=np.float64))

        whole = self.operators["10"]
        self.assertTrue(0 <= whole.rank <= 32)
        expected_p = np.maximum(
            0.0, np.einsum("di,de,ei->i", whole.U, self.scatter.P, whole.U, optimize=False)
        )
        expected_wb = np.maximum(
            0.0,
            np.einsum(
                "di,de,ei->i", whole.U, self.scatter.W + self.scatter.B, whole.U, optimize=False
            ),
        )
        np.testing.assert_array_equal(whole.p_values, expected_p)
        np.testing.assert_array_equal(whole.w_values, expected_wb)
        np.testing.assert_allclose(whole.a, 0.75 * expected_p / (expected_p + expected_wb + 1e-6), rtol=0.0, atol=0.0)
        whole_eigenvalues = np.linalg.eigvalsh(whole.A)
        self.assertGreaterEqual(float(whole_eigenvalues.min()), 0.25 - 1e-10)
        self.assertLessEqual(float(whole_eigenvalues.max()), 1.0 + 1e-10)

        dual, random = self.operators["12"], self.operators["11"]
        self.assertEqual(random.rank, dual.rank)
        np.testing.assert_array_equal(random.a, dual.a)
        self.assertLessEqual(np.linalg.norm(dual.Q.T @ random.U), 1e-12)
        generator = np.random.Generator(np.random.PCG64(dual.head_seed))
        gaussian = generator.standard_normal((1024, dual.rank), dtype=np.float64)
        projected = (np.eye(1024) - dual.Q @ dual.Q.T) @ gaussian
        qr, triangular = np.linalg.qr(projected, mode="reduced")
        signs = np.where(np.diag(triangular) < 0.0, -1.0, 1.0)
        qr *= signs[None, :]
        np.testing.assert_array_equal(random.U, qr)
        self.assertTrue(np.all(np.diag(np.linalg.qr(projected, mode="reduced")[1]) * signs > 0.0))
        random_eigenvalues = np.linalg.eigvalsh(random.A)
        self.assertGreaterEqual(float(random_eigenvalues.min()), 0.25 - 1e-10)
        self.assertLessEqual(float(random_eigenvalues.max()), 1.0 + 1e-10)

    def test_whole_soft_nap_rank_matches_discriminative_effective_rank(self):
        dimension = 1024
        mu = np.zeros(dimension, dtype=np.float64)
        P = np.zeros((dimension, dimension), dtype=np.float64)
        P[0, 0] = 2.0
        P[1, 1] = 1.0
        B = np.zeros_like(P)
        B[0, 0] = 1.0
        W = np.zeros_like(P)
        S = np.zeros_like(P)
        scatter = BoundedScatter(
            mu=mu,
            P=P,
            B=B,
            W=W,
            S=S,
            M=P.copy(),
            prompt_tensor=np.zeros((1, 18, dimension), dtype=np.float64),
            prompt_keys=("rank-match",),
            prompt_sources=("official",),
            normalized_prompt_weights=np.ones(1, dtype=np.float64),
            eta_source=0.0,
        )
        Q, _values, _tol = _positive_eigenspace(B, max_rank=17)
        R = np.eye(dimension, dtype=np.float64) - Q @ Q.T
        self.assertEqual(np.linalg.matrix_rank(P), 2)
        self.assertEqual(np.linalg.matrix_rank(R @ scatter.M @ R), 1)

        operators = fit_track_n_operators(scatter, head_seed=101)
        whole_default = fit_bounded_operator(scatter, arm="10", head_seed=101)
        dual, random = operators["12"], operators["11"]
        self.assertEqual(dual.rank, 1)
        self.assertEqual(random.rank, 1)
        self.assertEqual(operators["10"].rank, 1)
        self.assertEqual(whole_default.rank, dual.rank)
        np.testing.assert_array_equal(operators["10"].a.shape, dual.a.shape)

    def test_bounded_persistence_creates_nested_leaf_safely(self):
        project_root = pathlib.Path(
            tempfile.mkdtemp(prefix="r08_bounded_artifact_audit_", dir="/private/tmp")
        )
        run_root = project_root / "runs" / "NTL-R08"
        run_root.mkdir(parents=True)
        artifact_dir = run_root / "sol_audit" / "nested_leaf"
        self.assertFalse(artifact_dir.exists())
        safe_dir = _ensure_bounded_artifact_dir(artifact_dir, project_root=project_root)
        self.assertTrue(safe_dir.is_dir())
        self.assertFalse(safe_dir.is_symlink())
        with self.assertRaises(ValueError):
            _ensure_bounded_artifact_dir(
                str(run_root / "unsafe" / ".." / "traversal"), project_root=project_root
            )
        outside_dir = pathlib.Path(
            tempfile.mkdtemp(prefix="r08_bounded_symlink_target_", dir="/private/tmp")
        )
        symlink_dir = run_root / "symlink_leaf"
        symlink_dir.symlink_to(outside_dir, target_is_directory=True)
        with self.assertRaises(ValueError):
            _ensure_bounded_artifact_dir(symlink_dir / "child", project_root=project_root)

        operator = self.operators["12"]
        result = {
            "fold_report": {"fold": 2},
            "arm": "12",
            "arm_name": "discriminative_bounded_dual",
            "operator": operator,
            "fit_indices": np.arange(2, dtype=np.int64),
            "validation_indices": np.arange(2, dtype=np.int64),
            "logits": np.zeros((2, 18), dtype=np.float32),
            "probabilities": np.full((2, 18), 1.0 / 18.0, dtype=np.float64),
            "validation_labels": np.zeros(2, dtype=np.int64),
            "carrier_fit_sha256": "a" * 64,
            "mask_stream_sha256": "b" * 64,
            "geometry": {"prompt_trace_ratio": 1.0},
        }
        hashes = _persist_bounded_artifacts(
            result, artifact_dir, project_root=project_root
        )
        self.assertEqual(len(hashes), 2)
        npz_path = next(safe_dir.glob("*.npz"))
        json_path = next(safe_dir.glob("*.json"))
        self.assertTrue(npz_path.is_file())
        self.assertTrue(json_path.is_file())
        with np.load(npz_path, allow_pickle=False) as archive:
            self.assertIn("A", archive.files)
            self.assertEqual(archive["A"].dtype, np.float64)
        with json_path.open(encoding="utf-8") as stream:
            manifest = json.load(stream)
        self.assertEqual(manifest["sha256"][npz_path.name], hashes[npz_path.name])

    def test_malformed_complete_prompts_fail_closed(self):
        rows = 17
        vectors = np.zeros((rows, 1024), dtype=np.float64)
        labels = list(contracts.LABELS[:17])
        prompt_keys = ["bad"] * rows
        pools = ["official"] * rows
        with self.assertRaisesRegex(ValueError, "17 rows"):
            build_complete_prompt_tensor(
                vectors, labels, prompt_keys, pools,
                official_train_indices=np.arange(rows), p1_indices=np.empty(0, dtype=np.int64),
            )
        labels = list(contracts.LABELS)
        labels[-1] = labels[0]
        vectors = np.zeros((18, 1024), dtype=np.float64)
        prompt_keys = ["duplicate"] * 18
        pools = ["official"] * 18
        with self.assertRaisesRegex(ValueError, "duplicate classes"):
            build_complete_prompt_tensor(
                vectors, labels, prompt_keys, pools,
                official_train_indices=np.arange(18), p1_indices=np.empty(0, dtype=np.int64),
            )

    def test_zero_rank_source_attenuation_and_singular_guards(self):
        all_zero = np.zeros((3, 18, 1024), dtype=np.float64)
        all_zero[:, :, 4] = np.arange(18, dtype=np.float64)[None, :] - 8.5
        zero_scatter = _compute_scatter_moments(
            all_zero, ("official", "official", "p1"), eta_source=0.0
        )
        self.assertTrue(np.array_equal(zero_scatter.P, np.zeros((1024, 1024))))
        self.assertGreater(float(np.trace(zero_scatter.B)), 0.0)
        zero_operators = fit_track_n_operators(zero_scatter, head_seed=7)
        for operator in zero_operators.values():
            self.assertFalse(operator.mechanism_active)
            np.testing.assert_array_equal(operator.A, np.eye(1024, dtype=np.float64))
            self.assertTrue(np.isfinite(operator.a).all())

        rng = np.random.default_rng(910)
        tensor = rng.normal(size=(5, 18, 1024)) * 0.03
        tensor[:3] += rng.normal(size=(3, 1, 1024))
        class_shift = rng.normal(size=(18, 1024)) * 0.2
        tensor[:3] += class_shift
        source_class_shift = np.linspace(-0.1, 0.1, 18)[:, None] * np.eye(18, 1024)
        tensor[3:] += class_shift + source_class_shift[None, :, :]
        base = _compute_scatter_moments(tensor, ("official",) * 3 + ("p1",) * 2, eta_source=0.0)
        attenuated = _compute_scatter_moments(
            tensor, ("official",) * 3 + ("p1",) * 2, eta_source=1.0
        )
        np.testing.assert_array_equal(attenuated.M, attenuated.P + attenuated.S)
        self.assertGreater(float(np.trace(attenuated.S)), 0.0)
        source_operators = fit_track_n_operators(attenuated, head_seed=88)
        dual = source_operators["12"]
        self.assertLessEqual(np.linalg.norm(dual.A @ dual.Q - dual.Q, ord=2), 1e-10)
        for operator in source_operators.values():
            eig = np.linalg.eigvalsh(operator.A)
            self.assertGreaterEqual(float(eig.min()), 0.25 - 1e-10)
            self.assertLessEqual(float(eig.max()), 1.0 + 1e-10)
        self.assertEqual(base.eta_source, 0.0)

    def test_heldout_geometry_exact_ratios_and_unavailable_denominators(self):
        prompt = np.zeros((2, 18, 1024), dtype=np.float64)
        class_axis = np.zeros(1024, dtype=np.float64)
        class_axis[1] = 1.0
        for p in range(2):
            prompt_shift = -5.0 if p == 0 else 5.0
            for c in range(18):
                prompt[p, c, 0] = prompt_shift
                prompt[p, c, 1] = float(c - 8.5)
        A = np.eye(1024, dtype=np.float64)
        A[0, 0] = 0.5
        result = compute_heldout_geometry_ratios(A, prompt)
        self.assertAlmostEqual(result["prompt_trace_ratio"], 0.25, places=12)
        self.assertAlmostEqual(result["between_class_trace_ratio"], 1.0, places=12)
        self.assertAlmostEqual(result["prompt_trace_reduction_pct"], 75.0, places=10)
        self.assertAlmostEqual(result["between_class_retention_pct"], 100.0, places=10)

        class_only = prompt.copy()
        class_only[:, :, 0] = 0.0
        class_A = np.eye(1024, dtype=np.float64)
        class_A[1, 1] = 0.2
        class_result = compute_heldout_geometry_ratios(class_A, class_only)
        self.assertEqual(class_result["prompt_trace_ratio"], "UNAVAILABLE")
        self.assertAlmostEqual(class_result["between_class_trace_ratio"], 0.04, places=12)
        zero_result = compute_heldout_geometry_ratios(np.eye(1024), np.zeros_like(prompt))
        self.assertEqual(zero_result["prompt_trace_ratio"], "UNAVAILABLE")
        self.assertEqual(zero_result["between_class_trace_ratio"], "UNAVAILABLE")

    def test_end_to_end_four_arm_two_epoch_synthetic_split(self):
        prompt_roles = [(f"official-{p}", "official") for p in range(19)]
        prompt_roles += [("p1-0", "p1"), ("p2-0", "p2")]
        labels, prompt_keys, pools = _metadata_for_prompts(prompt_roles)
        raw = _raw_blocks_fixture(len(labels), block_width=30, seed=166)
        official = np.arange(0, 18 * 18, dtype=np.int64)
        validation = np.arange(18 * 18, 19 * 18, dtype=np.int64)
        p1 = np.arange(19 * 18, 20 * 18, dtype=np.int64)
        p2 = np.arange(20 * 18, 21 * 18, dtype=np.int64)
        source_groups = pools.copy()

        class CountingContentionMonitor:
            def __init__(self):
                self.boundaries = 0

            def fit_boundary(self):
                self.boundaries += 1

            def check(self, force=False):
                self.boundaries += 1

        monitor = CountingContentionMonitor()
        stop_boundaries = []

        def stop_check(boundary="mixer"):
            stop_boundaries.append(str(boundary))
            return False

        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        started = time.perf_counter()
        try:
            with threadpool_limits(limits=1):
                result = run_track_n_matrix(
                    raw,
                    labels,
                    prompt_keys,
                    source_groups,
                    official_train_indices=official,
                    p1_indices=p1,
                    p2_indices=p2,
                    validation_indices=validation,
                    excluded_fold_indices=validation,
                    row_pools=pools,
                    seed=20261207,
                    fold=2,
                    epochs=2,
                    device="cpu",
                    contention_monitor=monitor,
                    stop_check=stop_check,
                )
        finally:
            torch.set_num_threads(previous_threads)
        self.assertEqual(set(result["arms"]), {"08", "10", "11", "12"})
        self.assertTrue(result["shared"]["carrier_fit_excludes_p2"])
        self.assertTrue(result["shared"]["scatter_excludes_p2"])
        self.assertTrue(result["shared"]["d2_policy_shared"])
        self.assertGreater(monitor.boundaries, 0)
        self.assertGreater(len(stop_boundaries), 0)
        self.assertEqual(len({arm["carrier_fit_sha256"] for arm in result["arms"].values()}), 1)
        self.assertEqual(len({arm["carrier_output_sha256"] for arm in result["arms"].values()}), 1)
        self.assertEqual(len({arm["mask_stream_sha256"] for arm in result["arms"].values()}), 1)
        for arm_id, arm_result in result["arms"].items():
            self.assertEqual(arm_result["logits"].shape, (18, 18))
            self.assertTrue(np.isfinite(arm_result["logits"]).all())
            self.assertLessEqual(arm_result["single_passage_max_abs_diff"], 1e-6)
            self.assertIn("prompt_trace_ratio", arm_result["geometry"])
            self.assertTrue(arm_result["fold_report"]["assertions"]["carrier_excludes_p2"])
            self.assertEqual(arm_result["fold_report"]["prep_seed"], 20261209)
            self.assertEqual(arm_result["fold_report"]["head_seed"], 20261227)
        self.assertGreaterEqual(time.perf_counter() - started, 0.0)


if __name__ == "__main__":
    unittest.main()
