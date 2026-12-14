from __future__ import annotations

import hashlib
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from whatsllm.experiments.r08 import contracts
from whatsllm.experiments.r08.mixer import (
    LayerwiseStyleMixer,
    MixerReadoutModel,
    atom_labels,
    compose_uniform_carrier,
    fit_mixer_carrier,
    fit_predict_mixer_split,
    sample_atom_masks,
    transform_mixer_atoms,
    width_allocation,
)


def _block_fixture(
    backbones: tuple[str, ...],
    n_rows: int,
    block_width: int,
    *,
    seed: int,
) -> dict[str, dict[tuple[int, int], np.ndarray]]:
    rng = np.random.default_rng(seed)
    result: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    row_signal = rng.normal(size=(n_rows, 1))
    for backbone_index, backbone in enumerate(backbones):
        blocks: dict[tuple[int, int], np.ndarray] = {}
        for depth in range(3):
            for pool in range(3):
                values = rng.normal(size=(n_rows, block_width)).astype(np.float64)
                values += row_signal * (0.1 + 0.01 * (depth * 3 + pool + backbone_index))
                blocks[(depth, pool)] = values
        result[backbone] = blocks
    return result


def _unit_atom_fixture(n_rows: int, backbones: tuple[str, ...], widths: tuple[int, ...], *, seed: int):
    rng = np.random.default_rng(seed)
    return {
        backbone: rng.normal(size=(n_rows, 15, width)).astype(np.float32)
        for backbone, width in zip(backbones, widths, strict=True)
    }


def _synthetic_split_fixture():
    backbones = contracts.BACKBONE_ORDER
    n_official, n_p1, n_p2, n_val = 540, 36, 36, 36
    n_rows = n_official + n_p1 + n_p2 + n_val
    matrices = _block_fixture(backbones, n_rows, 88, seed=772)
    official = np.arange(0, n_official)
    p1 = np.arange(n_official, n_official + n_p1)
    p2 = np.arange(n_official + n_p1, n_official + n_p1 + n_p2)
    val = np.arange(n_official + n_p1 + n_p2, n_rows)
    pools = np.asarray(["official"] * n_official + ["P1"] * n_p1 + ["P2"] * n_p2 + ["official"] * n_val, dtype=object)
    labels: list[str] = []
    prompts: list[str] = []
    sources: list[str] = []
    for split, count, source in (
        ("off", n_official, "official"),
        ("p1", n_p1, "external"),
        ("p2", n_p2, "external"),
        ("val", n_val, "official"),
    ):
        for offset in range(count):
            label_id = offset % contracts.NUM_CLASSES
            labels.append(contracts.LABELS[label_id])
            prompts.append(f"{split}-prompt-{offset // contracts.NUM_CLASSES}")
            sources.append(source)
    return matrices, labels, prompts, sources, official, p1, p2, val, pools


class R08MixerTests(unittest.TestCase):
    def test_layer_offsets_raw_difference_sign_and_constant_scale(self) -> None:
        raw = np.arange(contracts.BACKBONE_SPECS["modernbert-large"]["width"], dtype=np.float32)[None, :]
        hidden = contracts.BACKBONE_SPECS["modernbert-large"]["hidden"]
        for depth in range(3):
            for pool in range(3):
                block = contracts.slice_backbone_block(raw, "modernbert-large", depth, pool)
                start = hidden * (3 * depth + pool)
                np.testing.assert_array_equal(block, raw[:, start : start + hidden])

        roster = contracts.BACKBONE_ORDER[:2]
        matrices = _block_fixture(roster, 540, 64, seed=19)
        blocks = matrices[roster[0]]
        # Force a constant difference coordinate; the difference scaler must
        # retain scale one for that coordinate.
        blocks[(0, 0)][:, 8] = 2.0
        blocks[(1, 0)][:, 7] = blocks[(0, 0)][:, 7] + 3.0
        pools = ["official"] * 530 + ["P1"] * 4 + ["P2"] * 2 + ["official"] * 4
        carrier = fit_mixer_carrier(
            matrices,
            np.arange(0, 530),
            np.arange(530, 534),
            p2_indices=np.arange(534, 536),
            excluded_fold_indices=np.arange(536, 540),
            row_pools=pools,
            backbones=roster,
            prep_seed=71,
        )
        fit = carrier.per_backbone[roster[0]]
        self.assertEqual(fit.scaler.scale_[fit.block_slices[(0, 0)].start + 8], 1.0)
        diff_75_50_mean = blocks[(1, 0)] - blocks[(0, 0)]
        np.testing.assert_allclose(fit.diff_scalers[(1, 0, 0)].mean_, diff_75_50_mean[:534].mean(axis=0))
        self.assertEqual(fit.diff_scalers[(1, 0, 0)].scale_[7], 1.0)
        diff_100_75_std = blocks[(2, 1)] - blocks[(1, 1)]
        np.testing.assert_allclose(fit.diff_scalers[(2, 1, 1)].mean_, diff_100_75_std[:534].mean(axis=0))

    def test_width_allocations_parameter_counts_and_uniform_gate_counts(self) -> None:
        rosters = (
            (contracts.BACKBONE_ORDER, (256, 256, 256, 256), 60),
            (contracts.BACKBONE_ORDER[:3], (342, 341, 341), 45),
            (contracts.BACKBONE_ORDER[:2], (512, 512), 30),
        )
        for backbones, expected_widths, expected_gates in rosters:
            self.assertEqual(width_allocation(backbones), expected_widths)
            self.assertEqual(sum(width_allocation(backbones)), 1024)
            mixer = LayerwiseStyleMixer(backbones, gate_mode="learned")
            model = MixerReadoutModel(mixer)
            self.assertEqual(model.parameter_counts["readout"], 623_826)
            self.assertEqual(model.parameter_counts["gates"], expected_gates)
            self.assertEqual(model.parameter_counts["total"], 623_826 + expected_gates)
        uniform = MixerReadoutModel(
            LayerwiseStyleMixer(contracts.BACKBONE_ORDER, representation="l100_only", gate_mode="uniform")
        )
        self.assertEqual(uniform.parameter_counts, {"readout": 623_826, "gates": 0, "total": 623_826})
        with self.assertRaises(ValueError):
            width_allocation(("modernbert-large", "unknown-model"))

    def test_zero_gate_identity_with_identical_masks(self) -> None:
        backbones = contracts.BACKBONE_ORDER[:2]
        atoms = _unit_atom_fixture(7, backbones, (512, 512), seed=87)
        masks = sample_atom_masks(7, backbones, 15, p=0.1, rng=np.random.default_rng(21))
        learned = LayerwiseStyleMixer(backbones, gate_mode="learned", atom_dropout=0.1)
        uniform = LayerwiseStyleMixer(backbones, gate_mode="uniform", atom_dropout=0.1)
        learned.train()
        uniform.train()
        out_learned = learned(atoms, atom_masks=masks)
        out_uniform = uniform(atoms, atom_masks=masks)
        self.assertLessEqual(float(torch.max(torch.abs(out_learned - out_uniform)).detach()), 1e-7)
        self.assertEqual(float(learned.gate_regularization().detach()), 0.0)
        self.assertEqual(float(uniform.gate_regularization().detach()), 0.0)

    def test_all_dropped_recovery_restores_every_atom(self) -> None:
        backbones = contracts.BACKBONE_ORDER[:2]
        atoms = _unit_atom_fixture(4, backbones, (512, 512), seed=88)
        mixer = LayerwiseStyleMixer(backbones, gate_mode="learned", atom_dropout=0.1)
        mixer.train()
        full = {name: np.ones((4, 15), dtype=np.float32) for name in backbones}
        all_dropped = {name: np.ones((4, 15), dtype=np.float32) for name in backbones}
        for name in backbones:
            all_dropped[name][0] = 0.0
        full_out, _ = mixer(atoms, atom_masks=full, return_details=True)
        recovered_out, details = mixer(atoms, atom_masks=all_dropped, return_details=True)
        self.assertTrue(torch.isfinite(recovered_out).all())
        self.assertTrue(torch.equal(recovered_out[0], full_out[0]))
        for name in backbones:
            self.assertTrue(torch.all(details["masks"][name][0] == 1))
            self.assertAlmostEqual(float(details["effective_gates"][name][0].sum().detach()), 1.0, places=7)

    def test_p2_and_excluded_rows_do_not_affect_carrier_or_validation_atoms(self) -> None:
        backbones = contracts.BACKBONE_ORDER[:2]
        matrices = _block_fixture(backbones, 560, 64, seed=102)
        pools = np.asarray(["official"] * 530 + ["P1"] * 4 + ["P2"] * 5 + ["official"] * 21, dtype=object)
        official = np.arange(530)
        p1 = np.arange(530, 534)
        p2 = np.arange(534, 539)
        excluded = np.arange(539, 549)
        validation = np.arange(549, 560)
        first = fit_mixer_carrier(
            matrices,
            official,
            p1,
            p2_indices=p2,
            excluded_fold_indices=excluded,
            row_pools=pools,
            backbones=backbones,
            prep_seed=20261207,
        )
        changed = {name: {key: value.copy() for key, value in blocks.items()} for name, blocks in matrices.items()}
        rng = np.random.default_rng(4)
        for blocks in changed.values():
            for value in blocks.values():
                value[p2] = rng.normal(size=value[p2].shape) * 1000
        second = fit_mixer_carrier(
            changed,
            official,
            p1,
            p2_indices=p2,
            excluded_fold_indices=excluded,
            row_pools=pools,
            backbones=backbones,
            prep_seed=20261207,
        )
        first_atoms = transform_mixer_atoms(first, matrices, validation)
        second_atoms = transform_mixer_atoms(second, changed, validation)
        for name in backbones:
            a, b = first.per_backbone[name], second.per_backbone[name]
            np.testing.assert_array_equal(a.scaler.mean_, b.scaler.mean_)
            np.testing.assert_array_equal(a.scaler.scale_, b.scaler.scale_)
            np.testing.assert_array_equal(a.pca.components_, b.pca.components_)
            np.testing.assert_array_equal(a.pca.mean_, b.pca.mean_)
            for key in a.diff_scalers:
                np.testing.assert_array_equal(a.diff_scalers[key].mean_, b.diff_scalers[key].mean_)
                np.testing.assert_array_equal(a.diff_scalers[key].scale_, b.diff_scalers[key].scale_)
            self.assertEqual(float(np.max(np.abs(first_atoms[name] - second_atoms[name]))), 0.0)
        with self.assertRaisesRegex(ValueError, "overlap"):
            fit_mixer_carrier(
                matrices,
                np.concatenate((official, p2)),
                p1,
                p2_indices=p2,
                excluded_fold_indices=excluded,
                row_pools=pools,
                backbones=backbones,
                prep_seed=20261207,
            )

    def test_deterministic_eval_singleton_multirow_parity_and_uniform_carrier(self) -> None:
        backbones = contracts.BACKBONE_ORDER[:2]
        atoms = _unit_atom_fixture(6, backbones, (512, 512), seed=42)
        model = MixerReadoutModel(LayerwiseStyleMixer(backbones, gate_mode="uniform", atom_dropout=0.1))
        model.eval()
        with torch.inference_mode():
            batch_logits, batch_embedding, batch_carrier = model(atoms, return_carrier=True)
            one_logits, one_embedding, one_carrier = model(
                {name: values[2:3] for name, values in atoms.items()}, return_carrier=True
            )
        self.assertLessEqual(float(torch.max(torch.abs(batch_logits[2:3] - one_logits))), 1e-6)
        self.assertLessEqual(float(torch.max(torch.abs(batch_embedding[2:3] - one_embedding))), 1e-6)
        self.assertLessEqual(float(torch.max(torch.abs(batch_carrier[2:3] - one_carrier))), 1e-6)
        numpy_carrier = compose_uniform_carrier(atoms)
        self.assertEqual(numpy_carrier.shape, (6, 1024))
        self.assertEqual(numpy_carrier.dtype, np.float32)
        self.assertTrue(np.isfinite(numpy_carrier).all())

    def test_end_to_end_rows_05_to_09_two_epoch_synthetic(self) -> None:
        matrices, labels, prompts, sources, official, p1, p2, val, pools = _synthetic_split_fixture()
        n_val = len(val)
        backbones = contracts.BACKBONE_ORDER

        class RecordingMonitor:
            def __init__(self) -> None:
                self.calls: list[bool] = []

            def check(self, force: bool = False):
                self.calls.append(force)
                return {"safe": True}

        cases = (
            ("05", backbones, "l100_only", "uniform"),
            ("06", backbones[:3], "all_depths_diffs", "learned"),
            ("07", backbones[:2], "all_depths_diffs", "learned"),
            ("08", backbones, "all_depths_diffs", "uniform"),
            ("09", backbones, "all_depths_diffs", "learned"),
        )
        for row_id, roster, representation, gate_mode in cases:
            with self.subTest(row=row_id):
                with tempfile.TemporaryDirectory() as tmp_dir:
                    tmp_root = pathlib.Path(tmp_dir)
                    leaf = tmp_root / "runs" / "NTL-R08" / "f1_f2" / "row06" / "fold_0"
                    artifact_args = {}
                    monitor = RecordingMonitor() if row_id == "05" else None
                    stop_calls: list[str] = []

                    def keep_running() -> bool:
                        stop_calls.append("check")
                        return False

                    if row_id == "06":
                        self.assertFalse(leaf.exists())
                        artifact_args = {"artifact_dir": leaf, "project_root": tmp_root}
                    result = fit_predict_mixer_split(
                        matrices,
                        labels,
                        prompts,
                        sources,
                        official_train_indices=official,
                        p1_indices=p1,
                        p2_indices=p2,
                        validation_indices=val,
                        excluded_fold_indices=val,
                        row_pools=pools,
                        backbones=roster,
                        representation=representation,
                        gate_mode=gate_mode,
                        prep_seed=20261207,
                        head_seed=20261207,
                        mask_seed=20261207,
                        epochs=2,
                        batch_size=144,
                        device="cpu",
                        fold=int(row_id),
                        contention_monitor=monitor,
                        stop_check=keep_running,
                        **artifact_args,
                    )
                    if row_id == "05":
                        self.assertEqual(monitor.calls, [True, False, False, False, False, True])
                        self.assertEqual(len(stop_calls), 6)
                    if row_id == "06":
                        self.assertTrue(leaf.is_dir())
                        artifact_hashes = result["artifact_sha256"]
                        self.assertEqual(len(artifact_hashes), 3)
                        self.assertEqual(
                            {path.name for path in leaf.iterdir()}, set(artifact_hashes)
                        )
                        for name, digest in artifact_hashes.items():
                            self.assertEqual(len(digest), 64)
                            self.assertEqual(
                                hashlib.sha256((leaf / name).read_bytes()).hexdigest(), digest
                            )
                self.assertEqual(result["logits"].shape, (n_val, 18))
                self.assertTrue(np.isfinite(result["logits"]).all())
                self.assertTrue(np.isfinite(result["probabilities"]).all())
                report = result["fold_report"]
                self.assertTrue(report["assertions"]["carrier_excludes_p2"])
                self.assertTrue(report["assertions"]["carrier_excludes_heldout"])
                self.assertEqual(report["parameter_counts"]["readout"], 623_826)
                self.assertEqual(set(report["gates"]), set(roster))
                self.assertTrue(np.isfinite(list(report["gate_entropy"]["by_backbone"].values())).all())
                self.assertTrue(np.isfinite(list(report["zero_vector_rates"].values())).all())
                self.assertTrue(all(0.0 <= value <= 1.0 for value in report["zero_vector_rates"].values()))

    def test_contention_on_epoch_one_stops_before_epoch_two(self) -> None:
        matrices, labels, prompts, sources, official, p1, p2, val, pools = _synthetic_split_fixture()

        class RaiseOnFirstEpoch:
            def __init__(self) -> None:
                self.calls: list[bool] = []

            def check(self, force: bool = False):
                self.calls.append(force)
                if not force:
                    raise contracts.ComputeContentionError(
                        {"gpu_id": 4, "reason": "synthetic epoch-one contention"}
                    )
                return {"safe": True}

        monitor = RaiseOnFirstEpoch()
        with self.assertRaises(contracts.ComputeContentionError):
            fit_predict_mixer_split(
                matrices,
                labels,
                prompts,
                sources,
                official_train_indices=official,
                p1_indices=p1,
                p2_indices=p2,
                validation_indices=val,
                excluded_fold_indices=val,
                row_pools=pools,
                backbones=contracts.BACKBONE_ORDER[:3],
                representation="all_depths_diffs",
                gate_mode="learned",
                epochs=3,
                device="cpu",
                contention_monitor=monitor,
            )
        self.assertEqual(monitor.calls, [True, False])

    def test_invalid_depth_pool_and_gate_mode_fail_fast(self) -> None:
        with self.assertRaises(ValueError):
            atom_labels("l75_only")
        with self.assertRaises(ValueError):
            LayerwiseStyleMixer(contracts.BACKBONE_ORDER[:2], gate_mode="adaptive")
        with self.assertRaises(ValueError):
            sample_atom_masks(2, contracts.BACKBONE_ORDER[:2], 5)


if __name__ == "__main__":
    unittest.main()
