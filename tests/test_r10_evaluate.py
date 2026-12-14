from __future__ import annotations

import ast
import hashlib
import json
import os
import pathlib
import tempfile
import unittest
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r10 import contracts, evaluate, run


def _synthetic_frame(model: str, *, seed: int = evaluate.PRIMARY_SEED, hits: int = 400, router: bool = False) -> pd.DataFrame:
    labels = np.tile(np.asarray(contracts.CANONICAL_LABELS, dtype=object), 50)
    n_rows = len(labels)
    label_indices = np.tile(np.arange(18, dtype=np.int64), 50)
    predicted = label_indices.copy()
    predicted[: n_rows - int(hits)] = (predicted[: n_rows - int(hits)] + 1) % 18
    probabilities = np.full((n_rows, 18), 0.1 / 17.0, dtype=np.float64)
    probabilities[np.arange(n_rows), predicted] = 0.9
    frame = pd.DataFrame({
        "id": [f"dev-{index:04d}" for index in range(n_rows)],
        "prompt_id": [f"prompt-{index // 18:02d}" for index in range(n_rows)],
        "fold": np.repeat(np.arange(5, dtype=np.int64), 180),
        "label": labels,
        "model": model,
        "seed": int(seed),
        "length_quartile": np.tile(np.repeat(np.arange(1, 5), [5, 4, 5, 4]), 50)[:n_rows],
    })
    for index, label in enumerate(contracts.CANONICAL_LABELS):
        frame[f"prob_{label}"] = probabilities[:, index]
        frame[f"p_{index:02d}"] = probabilities[:, index]
    if router:
        router_probabilities = np.full((n_rows, 3), 0.05, dtype=np.float64)
        group_lookup = np.empty(18, dtype=np.int64)
        for group_index, indices in enumerate(contracts.GROUP_INDICES.values()):
            group_lookup[np.asarray(indices, dtype=np.int64)] = group_index
        router_probabilities[np.arange(n_rows), group_lookup[label_indices]] = 0.9
        for index in range(3):
            frame[f"router_prob_{index}"] = router_probabilities[:, index]
    return frame


def _synthetic_frames(*, include_tracks: bool = True) -> list[pd.DataFrame]:
    frames = [
        _synthetic_frame("r08_Row10_B8", hits=411),
        _synthetic_frame("ref_C9", hits=406),
        _synthetic_frame("ref_B8", hits=384),
        _synthetic_frame("ref_7g", hits=371),
        _synthetic_frame("r08_Row06_B8", hits=405),
    ]
    if include_tracks:
        fixtures = {
            "R10-H00": 410, "R10-H00_linear": 411, "R10-H01": 408,
            "R10-H02": 415, "R10-H03": 409, "R10-H04": 407,
            "R10-P01": 410,
            "R10-P02": 417,
            "R10-P02_uniform": 408,
            "R10-P02_mean": 411,
            "R10-P03": 412,
            "R10-F01": 410,
            "R10-F02": 414,
            "R10-F03": 420,
            "R10-F03_B0": 418,
            "R10-F03_fixed": 416,
            "R10-S00": 411,
            "R10-S00_cap": 412,
            "R10-S01": 418,
            "R10-S02": 415,
            "R10-S02_full": 416,
        }
        conditional_hits = {
            "R10-H00_cond": 410, "R10-H00_linear_cond": 411, "R10-H01_cond": 408,
            "R10-H02_cond": 415, "R10-H03_cond": 409, "R10-H04_cond": 407,
        }
        for name, hits in fixtures.items():
            primary = _synthetic_frame(name, hits=hits)
            frames.append(primary)
            if name.startswith("R10-H"):
                frames.append(_synthetic_frame(f"{name}_2seed_mean", hits=hits))
                frames.append(_synthetic_frame(name, seed=evaluate.SECONDARY_SEED, hits=hits))
        for name, hits in conditional_hits.items():
            canonical = _synthetic_frame(name, hits=hits, router=name == "R10-H02_cond")
            canonical["estimand"] = "two_seed_average_conditionals_then_single_blend_alpha_0_5"
            frames.append(canonical)
            for seed in (evaluate.PRIMARY_SEED, evaluate.SECONDARY_SEED):
                child = _synthetic_frame(f"{name}_seed_child", seed=seed,
                                         hits=413 if name == "R10-H02_cond" and seed == evaluate.SECONDARY_SEED else hits)
                child["estimand"] = "single_seed_conditional_child"
                child["base_seed"] = int(seed)
                child["effective_seed"] = int(seed) + 10 * child["fold"].astype(np.int64)
                child["seed_fold_invariant"] = False
                frames.append(child)
        for name in ("R10-S00", "R10-S00_cap", "R10-S01", "R10-S02", "R10-S02_full"):
            original = next(frame for frame in frames if str(frame["model"].iloc[0]) == name and int(frame["seed"].iloc[0]) == evaluate.PRIMARY_SEED)
            original_probabilities = original[[f"prob_{label}" for label in contracts.CANONICAL_LABELS]].to_numpy()
            original_hits = int(np.sum(np.argmax(original_probabilities, axis=1) == np.tile(np.arange(18), 50)))
            frames.append(_synthetic_frame(name, seed=evaluate.SECONDARY_SEED, hits=original_hits))
    return frames


def _registry() -> dict[str, Any]:
    return {
        "promotion_gates": {
            "practical": {"min_hits": 420, "min_delta_hits": 9, "max_delta_ll": 0.02},
            "strong": {"min_hits": 423, "max_delta_ll": 0.02},
        }
    }


def _write_registry(root: pathlib.Path) -> pathlib.Path:
    path = root / "research" / "NTL-R10" / "EXPERIMENT_REGISTRY.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_registry(), sort_keys=True), encoding="utf-8")
    return path


def _synthetic_references() -> dict[str, pd.DataFrame]:
    dev = _synthetic_frame("ground-truth", hits=900).loc[:, ["id", "prompt_id", "fold", "label"]].copy()
    dev["source_group"] = "official"
    dev["text"] = "synthetic"
    p1 = pd.DataFrame({"id": ["p1-1"], "prompt_id": ["p1-prompt"], "fold": [-1], "label": [contracts.CANONICAL_LABELS[0]]})
    p2 = pd.DataFrame({"id": ["p2-1"], "prompt_id": ["p2-prompt"], "fold": [-1], "label": [contracts.CANONICAL_LABELS[0]]})
    for frame, source in ((p1, "p1"), (p2, "p2")):
        frame["source_group"] = source
    return {"dev": dev, "p1": p1, "p2": p2}


def _carrier_state_for_ids(
    ids: list[str] | tuple[str, ...],
    prompt_ids: list[str] | tuple[str, ...],
    *,
    scope: str = "outer",
    exclusions: tuple[int, ...] = (),
) -> contracts.CarrierState:
    id_values = tuple(str(value) for value in ids)
    prompt_values = tuple(str(value) for value in prompt_ids)
    fit_id_sha256 = hashlib.sha256("\n".join(id_values).encode("utf-8")).hexdigest()
    fit_prompt_sha256 = hashlib.sha256("\n".join(prompt_values).encode("utf-8")).hexdigest()
    carrier_sha256 = hashlib.sha256(
        json.dumps([scope, list(exclusions), fit_id_sha256, fit_prompt_sha256], separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return contracts.CarrierState(
        backbones=(), per_backbone={}, nap_mu=np.zeros(1, dtype=np.float64),
        nap_A=np.zeros((1, 1), dtype=np.float64), final_mean=np.zeros(296, dtype=np.float64),
        final_components=np.eye(296, dtype=np.float64), final_rms=1.0, prep_seed=20261207,
        scope=scope, exclusion_folds=tuple(exclusions), fit_id_sha256=fit_id_sha256,
        fit_prompt_sha256=fit_prompt_sha256, carrier_sha256=carrier_sha256,
    )


class R10EvaluateTests(unittest.TestCase):
    def test_persist_carrier_writes_attempt_scoped_numeric_npz_with_real_writer(self) -> None:
        class FixturePCA:
            def __init__(self, n_components: int, **_kwargs: Any) -> None:
                self.n_components = n_components

            def fit(self, values: np.ndarray) -> "FixturePCA":
                self.mean_ = values.mean(axis=0, dtype=np.float64)
                self.components_ = np.zeros((self.n_components, values.shape[1]), dtype=np.float64)
                diagonal = min(self.n_components, values.shape[1])
                self.components_[np.arange(diagonal), np.arange(diagonal)] = 1.0
                return self

        rng = np.random.default_rng(20261212)
        labels: list[str] = []
        prompt_keys: list[str] = []
        source_groups: list[str] = []
        ids: list[str] = []
        for prompt_index in range(17):
            source = "official" if prompt_index < 6 else "p1"
            for class_index, label in enumerate(contracts.CANONICAL_LABELS):
                labels.append(label)
                prompt_keys.append(f"{source}::prompt-{prompt_index:03d}")
                source_groups.append(source)
                ids.append(f"{source}-{prompt_index:03d}-{class_index:02d}")
        matrices: dict[str, np.ndarray] = {}
        for name in contracts.BACKBONE_ORDER:
            hidden = int(contracts.BACKBONE_SPECS[name]["hidden"])
            values = np.zeros((len(labels), int(contracts.BACKBONE_SPECS[name]["shape"][1])), dtype=np.float32)
            for depth in range(3):
                for pool in range(3):
                    start = (depth * 3 + pool) * hidden
                    values[:, start:start + 6] = rng.normal(size=(len(labels), 6)).astype(np.float32)
            matrices[name] = values

        with mock.patch.object(contracts, "PCA", FixturePCA):
            state, digest = contracts.fit_shared_carrier(
                matrices, labels, prompt_keys, source_groups, ids,
                scope="outer", exclusion_folds=(0,),
            )
        self.assertIsInstance(state, contracts.CarrierState)

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory).resolve()
            contexts = []
            for attempt in ("run-000", "run-001"):
                options = run.RunOptions(
                    project_dir=root,
                    cache_dir=pathlib.Path("runs/NTL-R07/frozen_embeddings_v2"),
                    runs_dir=pathlib.Path("runs/NTL-R10") / attempt,
                    research_dir=pathlib.Path("research/NTL-R10") / attempt,
                    registry_path=root / "research" / "NTL-R10" / "EXPERIMENT_REGISTRY.json",
                    stages=("replay",),
                    seeds=(evaluate.PRIMARY_SEED, evaluate.SECONDARY_SEED),
                )
                context = run.RunContext(options, _registry(), "a" * 64, {"environment": {}, "sha256": "b" * 64})
                context._persist_carrier(state, digest, scope="outer", exclusions=(0,), official_only=False)
                context._persist_carrier(state, digest, scope="outer", exclusions=(0,), official_only=False)
                self.assertEqual(len(context.carrier_paths), 1)
                contexts.append(context)

            paths = [context.carrier_paths[0] for context in contexts]
            self.assertNotEqual(paths[0], paths[1])
            self.assertEqual({path.parent.parent.name for path in paths}, {"run-000", "run-001"})
            for path in paths:
                self.assertEqual(path.parent.name, "carriers")
                with np.load(path, allow_pickle=False) as archive:
                    self.assertEqual(int(archive["official_only"][0]), 0)
                    self.assertEqual(archive["official_only"].dtype, np.dtype(np.int64))
                    for name in archive.files:
                        if name in {"scope_tag", "submission_clearance"}:
                            continue
                        value = np.asarray(archive[name])
                        self.assertTrue(np.issubdtype(value.dtype, np.number), name)
                        self.assertTrue(np.isfinite(value).all(), name)
                    np.testing.assert_array_equal(archive["carrier_digest_bytes"], np.frombuffer(bytes.fromhex(digest), dtype=np.uint8))

    def test_default_registry_and_standalone_eval_without_registry_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            registry = _write_registry(root)
            self.assertEqual(evaluate.default_registry_path(root), registry.resolve())
            runs_dir = root / "runs" / "NTL-R10" / "run-000"
            for frame in _synthetic_frames(include_tracks=False)[:3]:
                output = runs_dir / "oof" / frame["model"].iloc[0] / f"seed-{evaluate.PRIMARY_SEED}"
                output.mkdir(parents=True, exist_ok=True)
                for fold in range(5):
                    frame.loc[frame["fold"].eq(fold)].to_parquet(output / f"fold-{fold}.parquet", index=False)
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()):
                with self.assertRaisesRegex(ValueError, "unbound|manifest chain"):
                    run.main(["--project-dir", str(root), "--stages", "eval"])
            self.assertTrue(registry.is_file())

    def test_lockbox_registry_and_oof_are_rejected_before_any_file_open(self) -> None:
        for attack in ("registry", "oof"):
            with self.subTest(attack=attack), tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                registry = _write_registry(root)
                if attack == "registry":
                    bad_registry = root / "research" / "NTL-R10" / "Lockbox" / "registry.json"
                    bad_registry.parent.mkdir(parents=True, exist_ok=True)
                    bad_registry.write_text("{}", encoding="utf-8")
                else:
                    bad_oof = root / "runs" / "NTL-R10" / "run-000" / "oof" / "Lockbox" / "R10-P01" / f"seed-{evaluate.PRIMARY_SEED}" / "fold-0.parquet"
                    bad_oof.parent.mkdir(parents=True, exist_ok=True)
                    bad_oof.write_bytes(b"not parquet")
                calls: list[str] = []

                def forbidden_io(*_args: Any, **_kwargs: Any) -> Any:
                    calls.append("io")
                    raise AssertionError("protected artifact was opened")

                with mock.patch.object(pathlib.Path, "open", side_effect=forbidden_io), \
                        mock.patch.object(pathlib.Path, "read_bytes", side_effect=forbidden_io):
                    with self.assertRaises((ValueError, PermissionError)):
                        evaluate.run_evaluation(
                            root,
                            registry_path=bad_registry if attack == "registry" else registry,
                            runs_dir="runs/NTL-R10/run-000",
                        )
                self.assertEqual(calls, [])

    def test_frozen_primary_seed_replication_and_seed_keyed_dedup(self) -> None:
        secondary_only = [
            _synthetic_frame("r08_Row10_B8", hits=411),
            _synthetic_frame("ref_C9", hits=406),
            _synthetic_frame("ref_B8", hits=384),
            _synthetic_frame("R10-H02_cond", seed=evaluate.SECONDARY_SEED, hits=415),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            result = evaluate.evaluate_oof_frames(
                secondary_only, registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
            )
            self.assertEqual(result["primary_contrast"]["status"], "INCOMPLETE / MISSING")
            self.assertEqual(result["replication_gate"]["status"], "INCOMPLETE / MISSING")

        primary_only = secondary_only[:3] + [_synthetic_frame("R10-H02_cond", hits=415)]
        arbitrary_seed = primary_only + [_synthetic_frame("R10-H02_cond", seed=20261209, hits=416)]
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            result = evaluate.evaluate_oof_frames(
                arbitrary_seed, registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
            )
            self.assertEqual(result["replication_gate"]["status"], "INCOMPLETE / MISSING")

        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            result = evaluate.evaluate_oof_frames(
                primary_only, registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
            )
            self.assertEqual(result["replication_gate"]["status"], "INCOMPLETE / MISSING")

        duplicate_seed_frames = [primary_only[-1], _synthetic_frame("R10-H02_cond", seed=evaluate.SECONDARY_SEED, hits=414)]
        deduplicated = evaluate.deduplicate_oof_frames(duplicate_seed_frames)
        self.assertEqual(set(deduplicated["seed"].unique()), {evaluate.PRIMARY_SEED, evaluate.SECONDARY_SEED})
        with self.assertRaises(ValueError):
            evaluate.deduplicate_oof_frames([primary_only[-1], primary_only[-1]])

    def test_bootstrap_literal_self_tie_and_integer_ties(self) -> None:
        labels = np.tile(np.arange(18, dtype=np.int64), 50)
        prompts = np.repeat(np.arange(50), 18)
        probabilities = np.full((900, 18), 1.0 / 18.0, dtype=np.float64)
        result = evaluate.paired_prompt_cluster_bootstrap(probabilities, probabilities.copy(), labels, prompts)
        self.assertEqual(result["frac_pos"], 0.0)
        self.assertEqual(result["frac_neg"], 0.0)
        self.assertEqual(result["frac_tie"], 1.0)
        self.assertEqual(result["tie_draws"], 2000)
        self.assertIs(type(result["tie_draws"]), int)
        self.assertEqual(result["hits_delta_ci_low"], 0.0)
        self.assertEqual(result["hits_delta_ci_high"], 0.0)
        self.assertEqual(result["ll_delta_ci_low"], 0.0)
        self.assertEqual(result["ll_delta_ci_high"], 0.0)

    def test_exact_ties_preserve_first_canonical_class_and_malformed_rows_fail(self) -> None:
        raw = np.full((10_000, 18), 0.5 / 16.0, dtype=np.float64)
        raw[:, 0] = 0.25
        raw[:, 1] = 0.25
        canonical = evaluate.probability_matrix(raw)
        np.testing.assert_array_equal(canonical[:, 0], canonical[:, 1])
        np.testing.assert_array_equal(np.argmax(canonical, axis=1), np.zeros(10_000, dtype=np.int64))
        one_hot = np.zeros((1, 18), dtype=np.float64)
        one_hot[0, 0] = 1.0
        one_hot_canonical = evaluate.probability_matrix(one_hot)
        self.assertGreaterEqual(float(one_hot_canonical.min()), 1e-12)
        self.assertEqual(float(one_hot_canonical.min()), 1e-12)
        self.assertLessEqual(abs(float(one_hot_canonical.sum(dtype=np.float64)) - 1.0), 1e-12)
        with self.assertRaises(ValueError):
            evaluate.probability_matrix(np.zeros((1, 18), dtype=np.float64))
        invalid = np.full((1, 18), 1.0 / 18.0, dtype=np.float64)
        invalid[0, 0] += 0.01
        with self.assertRaises(ValueError):
            evaluate.probability_matrix(invalid)

    def test_floor_repair_keeps_first_winner_for_ten_thousand_exact_tie_rows(self) -> None:
        rng = np.random.default_rng(2026121201)
        raw = np.zeros((10_000, 18), dtype=np.float64)
        for row_index in range(len(raw)):
            tied_classes = rng.choice(18, size=2, replace=False)
            maximum = float(rng.uniform(0.44, 0.49))
            raw[row_index, tied_classes] = maximum
            active_count = int(rng.integers(1, 5))
            available = np.setdiff1d(np.arange(18), tied_classes, assume_unique=False)
            active = rng.choice(available, size=active_count, replace=False)
            residual = 1.0 - 2.0 * maximum
            raw[row_index, active] = residual * rng.dirichlet(np.ones(active_count))
        expected_winners = np.argmax(raw, axis=1)
        self.assertTrue(np.all(np.any(raw == 0.0, axis=1)))
        self.assertEqual(np.unique(raw, axis=0).shape[0], 10_000)
        canonical = evaluate.probability_matrix(raw)
        self.assertEqual(int(np.count_nonzero(np.argmax(canonical, axis=1) != expected_winners)), 0)
        self.assertGreaterEqual(float(canonical.min()), 1e-12)
        self.assertTrue(np.all(np.abs(canonical.sum(axis=1, dtype=np.float64) - 1.0) <= 1e-12))

    def test_floor_repair_accepts_ten_thousand_random_positive_untied_rows(self) -> None:
        rng = np.random.default_rng(2026121202)
        raw = np.exp(rng.uniform(-32.0, 0.0, size=(10_000, 18)))
        raw /= raw.sum(axis=1, keepdims=True, dtype=np.float64)
        sorted_rows = np.sort(raw, axis=1)
        self.assertTrue(np.all(raw > 0.0))
        self.assertTrue(np.all(np.diff(sorted_rows, axis=1) > 0.0))
        self.assertGreater(int(np.count_nonzero(raw < 1e-12)), 0)
        self.assertEqual(np.unique(raw, axis=0).shape[0], 10_000)
        canonical = evaluate.probability_matrix(raw)
        self.assertGreaterEqual(float(canonical.min()), 1e-12)
        self.assertTrue(np.all(np.abs(canonical.sum(axis=1, dtype=np.float64) - 1.0) <= 1e-12))

    def test_authoritative_oof_rejects_identity_truth_and_fold_tampering(self) -> None:
        truth = _synthetic_references()["dev"]
        clean = _synthetic_frame("R10-H02_cond", hits=415)
        self.assertEqual(len(evaluate._validate_authoritative_oof([clean], truth)[0]), 900)
        for column, replacement in (("id", "unknown-id"), ("prompt_id", "wrong-prompt"),
                                    ("fold", 0), ("label", contracts.CANONICAL_LABELS[1])):
            changed = clean.copy()
            changed.loc[0, column] = replacement
            if column == "fold":
                changed["fold"] = 0
            with self.subTest(column=column), self.assertRaises(ValueError):
                evaluate._validate_authoritative_oof([changed], truth)
        mixed_model = clean.copy()
        mixed_model.loc[0, "model"] = "R10-H00"
        with self.assertRaises(ValueError):
            evaluate._validate_authoritative_oof([mixed_model], truth)
        fractional = clean.copy()
        fractional["fold"] = fractional["fold"].astype(np.float64)
        fractional.loc[0, "fold"] = 0.5
        with self.assertRaisesRegex(ValueError, "integer"):
            evaluate.normalize_oof_frame(fractional)
        with self.assertRaisesRegex(ValueError, "integer"):
            evaluate._validate_authoritative_oof([fractional], truth)

    def test_average_before_blend_matches_track_h_frozen_aggregate(self) -> None:
        partition = tuple((name, tuple(indices)) for name, indices in contracts.GROUP_INDICES.items())
        rng = np.random.default_rng(77)
        anchor = rng.uniform(0.1, 1.0, size=(30, 18))
        anchor /= anchor.sum(axis=1, keepdims=True)
        conditionals = []
        for offset in (0.1, 0.9):
            item = {}
            for name, indices in partition:
                values = rng.uniform(offset, offset + 0.7, size=(30, len(indices)))
                item[name] = values / values.sum(axis=1, keepdims=True)
            conditionals.append(item)
        _averaged, actual = run._average_before_blend_conditionals(anchor, conditionals, partition)
        fit = run.track_h_experts.HArmFit(
            arm="R10-H02", members=("seed-a", "seed-b"), seeds=tuple(run.track_h_experts.SEEDS),
            exclusion_folds=(0,), scope="outer", split_code=1, partition=partition,
            train_rows=100, fit_sha256="a" * 64, seed_sha256=("b" * 64, "c" * 64),
            d2_class_mass=tuple([1.0 / 18.0] * 18), d2_source_mass=(),
        )
        seed_to_conditionals = dict(zip(fit.members, conditionals, strict=True))

        def one_model(member: str, _arm: str, _partition: Any, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
            standalone = np.tile(np.full((1, 18), 1.0 / 18.0), (len(z), 1))
            router = np.full((len(z), 3), 1.0 / 3.0)
            return standalone, router, seed_to_conditionals[member]

        with mock.patch.object(run.track_h_experts, "_one_model_prediction", side_effect=one_model):
            expected = run.track_h_experts.predict_h_arm(fit, np.zeros((30, 296)), anchor_probabilities=anchor)["conditional_probabilities"]
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)

    def test_primary_contrast_uses_canonical_two_seed_estimand(self) -> None:
        frames = [frame.copy() for frame in _synthetic_frames()]
        frames = [frame for frame in frames if not (
            str(frame["model"].iloc[0]) == "R10-H02_cond" or
            str(frame["model"].iloc[0]) == "R10-H02_cond_seed_child"
        )]
        canonical = _synthetic_frame("R10-H02_cond", hits=425, router=True)
        canonical["estimand"] = "two_seed_average_conditionals_then_single_blend_alpha_0_5"
        frames.append(canonical)
        for seed, hits in ((evaluate.PRIMARY_SEED, 390), (evaluate.SECONDARY_SEED, 413)):
            child = _synthetic_frame("R10-H02_cond_seed_child", seed=seed, hits=hits)
            child["estimand"] = "single_seed_conditional_child"
            frames.append(child)
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            result = evaluate.evaluate_oof_frames(
                frames, registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
            )
            self.assertEqual(result["primary_contrast"]["hits"], 425)

    def test_seed_child_provenance_rejects_duplicate_and_non_hex_records(self) -> None:
        for invalid_kind in ("duplicate", "non_hex", "wrong_effective"):
            fold_records = {}
            for fold in range(5):
                first = {"seed": evaluate.PRIMARY_SEED + 10 * fold,
                         "base_seed": evaluate.PRIMARY_SEED,
                         "effective_seed": evaluate.PRIMARY_SEED + 10 * fold,
                         "fold_invariant": False, "sha256": "a" * 64}
                second = {"seed": evaluate.SECONDARY_SEED + 10 * fold,
                          "base_seed": evaluate.SECONDARY_SEED,
                          "effective_seed": evaluate.SECONDARY_SEED + 10 * fold,
                          "fold_invariant": False, "sha256": "b" * 64}
                if invalid_kind == "duplicate":
                    second.update({"seed": first["seed"], "base_seed": first["base_seed"],
                                   "effective_seed": first["effective_seed"]})
                elif invalid_kind == "non_hex":
                    second["sha256"] = "B" * 64
                elif invalid_kind == "wrong_effective":
                    second["effective_seed"] += 1
                    second["seed"] = second["effective_seed"]
                fold_records[str(fold)] = {"R10-H02": {"fit_artifacts": {
                    "seed_weights_sha256": [first, second]}}}
            diagnostics = {"track_h_diagnostics": {"folds": fold_records}}
            with tempfile.TemporaryDirectory() as directory:
                root = pathlib.Path(directory)
                _write_registry(root)
                with self.assertRaisesRegex(ValueError, "seed-child provenance"):
                    evaluate.evaluate_oof_frames(
                        _synthetic_frames(), registry=_registry(), project_root=root,
                        runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
                        diagnostics=diagnostics,
                    )

    def test_exact_distinct_seed_children_pass_replication_with_verified_lineage(self) -> None:
        fold_records = {}
        for fold in range(5):
            children = [
                {"seed": evaluate.PRIMARY_SEED + 10 * fold,
                 "base_seed": evaluate.PRIMARY_SEED,
                 "effective_seed": evaluate.PRIMARY_SEED + 10 * fold,
                 "fold_invariant": False, "sha256": f"{2 * fold + 1:064x}"},
                {"seed": evaluate.SECONDARY_SEED + 10 * fold,
                 "base_seed": evaluate.SECONDARY_SEED,
                 "effective_seed": evaluate.SECONDARY_SEED + 10 * fold,
                 "fold_invariant": False, "sha256": f"{2 * fold + 2:064x}"},
            ]
            fold_records[str(fold)] = {"R10-H02": {"fit_artifacts": {"seed_weights_sha256": children}}}
        diagnostics = {"track_h_diagnostics": {"folds": fold_records}}
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            result = evaluate.evaluate_oof_frames(
                _synthetic_frames(), registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
                diagnostics=diagnostics, producer_lineage={"status": "COMPLETE"},
            )
            self.assertEqual(result["replication_gate"]["status"], "PASS")
            self.assertEqual(result["replication_gate"]["primary_seed"], evaluate.PRIMARY_SEED)
            self.assertEqual(result["replication_gate"]["second_seed"], evaluate.SECONDARY_SEED)

    def test_track_h_fold_one_effective_seed_children_match_the_frozen_adjustment(self) -> None:
        fold = 1
        records = [
            {"seed": 20261217, "base_seed": 20261207, "effective_seed": 20261217,
             "fold_invariant": False, "sha256": "a" * 64},
            {"seed": 20261218, "base_seed": 20261208, "effective_seed": 20261218,
             "fold_invariant": False, "sha256": "b" * 64},
        ]
        self.assertEqual([item["effective_seed"] for item in records], [20261217, 20261218])
        fold_records = {
            str(index): {"R10-H02": {"fit_artifacts": {"seed_weights_sha256": [
                {"seed": 20261207 + 10 * index, "base_seed": 20261207,
                 "effective_seed": 20261207 + 10 * index, "fold_invariant": False,
                 "sha256": f"{2 * index + 1:064x}"},
                {"seed": 20261208 + 10 * index, "base_seed": 20261208,
                 "effective_seed": 20261208 + 10 * index, "fold_invariant": False,
                 "sha256": f"{2 * index + 2:064x}"},
            ]}}} for index in range(5)
        }
        diagnostics = {"track_h_diagnostics": {"folds": fold_records}}
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            result = evaluate.evaluate_oof_frames(
                _synthetic_frames(), registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10" / "run-000",
                research_dir=root / "research" / "NTL-R10" / "run-000",
                diagnostics=diagnostics, producer_lineage={"status": "COMPLETE"},
            )
            self.assertEqual(result["replication_gate"]["status"], "PASS")

    def test_track_h_handler_emits_base_and_effective_seed_metadata_for_fold_one(self) -> None:
        references = _synthetic_references()
        dev = run._stable_rows(references["dev"].copy())

        class Context:
            options = SimpleNamespace(seeds=(evaluate.PRIMARY_SEED, evaluate.SECONDARY_SEED))

            def __init__(self) -> None:
                self.saved: dict[tuple[str, int], dict[str, Any]] = {}
                self.diagnostics: dict[str, Any] = {}

            def ensure_references(self) -> dict[str, pd.DataFrame]:
                return {name: frame.copy() for name, frame in references.items()}

            def optional_allowed(self, _seconds: float) -> bool:
                return False

            def p0(self, ids: Any) -> np.ndarray:
                return np.full((len(ids), 18), 1.0 / 18.0, dtype=np.float64)

            def save_oof(self, model: str, seed: int, values: Any, extras: Any = None) -> list[pathlib.Path]:
                self.saved[(model, seed)] = {"values": np.asarray(values).copy(), "extras": extras}
                return []

            def write_diagnostic(self, name: str, payload: Any) -> pathlib.Path:
                self.diagnostics[name] = payload
                return pathlib.Path("track_h_diagnostics.json")

        context = Context()

        def outer_d2(_context: Context, fold: int) -> tuple[Any, ...]:
            train = dev.loc[dev["fold"].astype(int).ne(fold)].reset_index(drop=True)
            validation = dev.loc[dev["fold"].astype(int).eq(fold)].reset_index(drop=True)
            state = SimpleNamespace(fit_id_sha256="c" * 64, fit_prompt_sha256="d" * 64, prep_seed=20261207)
            return train, validation, state, "e" * 64, np.zeros((len(train), 296)), np.zeros((len(validation), 296))

        def fake_fit(_z: Any, _y: Any, _sources: Any, arm: str, *, exclusion_folds: Any, **_kwargs: Any) -> Any:
            fold = int(tuple(exclusion_folds)[0])
            seeds = tuple(int(seed) + 10 * fold for seed in run.track_h_experts.SEEDS)
            records = [{"seed": seed, "sha256": f"{index + 1:064x}"}
                       for index, seed in enumerate(seeds)]
            return SimpleNamespace(
                arm=arm, members=(object(), object()), seeds=seeds,
                seed_sha256=tuple(record["sha256"] for record in records),
                fit_artifacts={"seed_weights_sha256": records},
                parameter_counts={"total": 1}, training_metadata={"split_code": fold},
                partition=run.track_h_experts._partition_for_arm(arm),
            )

        def fake_prediction(_member: Any, arm: str, partition: Any, z: Any) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
            conditional = {name: np.full((len(z), len(indices)), 1.0 / len(indices), dtype=np.float64)
                           for name, indices in partition}
            return (np.full((len(z), 18), 1.0 / 18.0), np.full((len(z), 3), 1.0 / 3.0), conditional)

        with mock.patch.object(run, "_outer_d2", side_effect=outer_d2), \
                mock.patch.object(run.track_h_experts, "fit_h_arm", side_effect=fake_fit), \
                mock.patch.object(run.track_h_experts, "_one_model_prediction", side_effect=fake_prediction), \
                mock.patch.object(run.track_h_experts, "blend_conditionals", side_effect=lambda p0, *_args, **_kwargs: p0.copy()):
            run._write_track_h(context)

        fold_one = context.diagnostics["track_h_diagnostics"]["folds"]["1"]["R10-H02"]
        records = fold_one["fit_artifacts"]["seed_weights_sha256"]
        self.assertEqual([(item["base_seed"], item["effective_seed"]) for item in records],
                         [(20261207, 20261217), (20261208, 20261218)])
        for base_seed, effective_seed in ((20261207, 20261217), (20261208, 20261218)):
            extras = context.saved[("R10-H02_cond_seed_child", base_seed)]["extras"]
            fold_rows = dev["fold"].astype(int).eq(1).to_numpy()
            self.assertTrue(np.all(np.asarray(extras["base_seed"])[fold_rows] == base_seed))
            self.assertTrue(np.all(np.asarray(extras["effective_seed"])[fold_rows] == effective_seed))

    def test_candidate_seed_08_does_not_replicate_itself(self) -> None:
        frames = _synthetic_frames()
        frames.extend((
            _synthetic_frame("R10-P01", seed=evaluate.SECONDARY_SEED, hits=440),
        ))
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            evaluate.evaluate_oof_frames(
                frames, registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
            )
            candidates = json.loads((root / "research" / "NTL-R10" / "CANDIDATES.json").read_text(encoding="utf-8"))
            p01_secondary = next(row for row in candidates["ranked_candidates"]
                                 if row["model"] == "R10-P01" and row["seed"] == evaluate.SECONDARY_SEED)
            self.assertFalse(p01_secondary["second_seed_pass"])

    def test_bootstrap_candidate_seed_is_distinct_and_track_s03_is_compared(self) -> None:
        frames = _synthetic_frames()
        frames.append(_synthetic_frame("R10-P01", seed=evaluate.SECONDARY_SEED, hits=412))
        for seed, hits in ((evaluate.PRIMARY_SEED, 416), (evaluate.SECONDARY_SEED, 417)):
            frames.append(_synthetic_frame("R10-S03", seed=seed, hits=hits))
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            evaluate.evaluate_oof_frames(
                frames, registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
            )
            bootstrap = pd.read_csv(root / "research" / "NTL-R10" / "paired_bootstrap.csv")
            key_columns = ["model", "seed", "reference", "reference_seed"]
            self.assertFalse(bootstrap.duplicated(key_columns).any())
            self.assertEqual(set(bootstrap["bootstrap_seed"].astype(int)), {evaluate.BOOTSTRAP_SEED})
            secondary = bootstrap.loc[
                bootstrap["model"].eq("R10-P01")
                & bootstrap["seed"].eq(evaluate.SECONDARY_SEED)
                & bootstrap["reference"].eq("r08_Row10_B8")
            ].iloc[0]
            self.assertEqual(int(secondary["seed"]), evaluate.SECONDARY_SEED)
            self.assertEqual(int(secondary["bootstrap_seed"]), evaluate.BOOTSTRAP_SEED)
            s01_s03 = bootstrap.loc[
                bootstrap["model"].eq("R10-S01") & bootstrap["reference"].eq("R10-S03")
            ]
            self.assertEqual(set(s01_s03["seed"].astype(int)), {evaluate.PRIMARY_SEED, evaluate.SECONDARY_SEED})
            self.assertTrue(np.array_equal(s01_s03["seed"].to_numpy(), s01_s03["reference_seed"].to_numpy()))
            ablation = json.loads((root / "research" / "NTL-R10" / "mechanism_ablation.json").read_text(encoding="utf-8"))
            self.assertEqual(ablation["track_gates"]["S01"]["R10-S03"]["right"], "R10-S03")

    def test_production_track_p_handler_reuses_ten_unordered_inner_fits(self) -> None:
        references = _synthetic_references()

        class Context:
            def __init__(self) -> None:
                self.options = SimpleNamespace(seeds=(evaluate.PRIMARY_SEED, evaluate.SECONDARY_SEED))
                self.p02_inner_fit_cache = run.track_p_coupling.P02InnerFitCache()
                self.saved: dict[tuple[str, int], np.ndarray] = {}
                self.diagnostics: dict[str, Any] = {}

            def ensure_references(self) -> dict[str, pd.DataFrame]:
                return {name: frame.copy() for name, frame in references.items()}

            def carrier(self, _exclusions: Any, *, scope: str, official_only: bool = False) -> tuple[Any, str]:
                state = SimpleNamespace(fit_id_sha256="c" * 64, fit_prompt_sha256="d" * 64, prep_seed=20261207)
                return state, "a" * 64

            def fit_rows(self, exclusions: Any) -> pd.DataFrame:
                official = references["dev"].loc[~references["dev"]["fold"].astype(int).isin(set(exclusions))]
                return pd.concat([official, references["p1"], references["p2"]], ignore_index=True, sort=False).sort_values("id", kind="stable").reset_index(drop=True)

            def transform_ids(self, _state: Any, row_ids: Any) -> np.ndarray:
                return np.zeros((len(row_ids), 296), dtype=np.float64)

            def p0(self, ids: Any) -> np.ndarray:
                return np.full((len(ids), 18), 1.0 / 18.0, dtype=np.float64)

            def optional_allowed(self, _seconds: float) -> bool:
                return False

            def save_oof(self, model: str, seed: int, values: Any) -> list[pathlib.Path]:
                self.saved[(model, seed)] = np.asarray(values).copy()
                return []

            def write_diagnostic(self, name: str, payload: Any) -> pathlib.Path:
                self.diagnostics[name] = payload
                return pathlib.Path("track_p_diagnostics.json")

        context = Context()
        dev = run._stable_rows(references["dev"].copy())

        def outer_d2(_context: Context, fold: int) -> tuple[Any, ...]:
            train = context.fit_rows((fold,))
            valid = dev.loc[dev["fold"].astype(int).eq(fold)].reset_index(drop=True)
            state = SimpleNamespace(fit_ids=tuple(train["id"].astype(str)), fit_id_sha256="c" * 64,
                                    fit_prompt_sha256="d" * 64, prep_seed=20261207)
            return train, valid, state, "b" * 64, np.zeros((len(train), 296)), np.zeros((len(valid), 296))

        def p02_model(*_args: Any, **_kwargs: Any) -> Any:
            return run.track_p_coupling.P02Model(
                np.zeros((18, 296)), np.zeros((48, 296)), np.zeros(48), {}, tuple({} for _ in range(48))
            )

        p01_model = run.track_p_coupling.P01Model(np.zeros((48, 296)), np.zeros(48), (), ())
        with mock.patch.object(run, "_outer_d2", side_effect=outer_d2), \
                mock.patch.object(run.track_p_coupling, "fit_p01", return_value=p01_model), \
                mock.patch.object(run.track_p_coupling, "fit_p02_shared_residual", side_effect=p02_model) as fitted_shared, \
                mock.patch.object(run.track_p_coupling, "pair_diagnostics", side_effect=lambda *_args, **_kwargs: {
                    "edges": [], "parameter_count": 1, "training_rows": 700, "heldout_rows": 180,
                    "triangles": {}, "weighted_coupling_residual_rms_by_group": {},
                    "within_group_false_positives": 0,
                }):
            run._write_track_p(context)
        cache = context.diagnostics["track_p_diagnostics"]["p02_inner_fit_cache"]
        self.assertEqual(cache["fit_count"], 10)
        self.assertEqual(set(cache["fit_counts"].values()), {1})
        self.assertEqual(set(cache["use_counts"].values()), {2})
        self.assertEqual(len(cache["fit_counts"]), 10)
        self.assertEqual(len(cache["use_counts"]), 10)
        self.assertEqual(fitted_shared.call_count, 15)

    def test_prelaunch_budget_gate_stops_before_next_core_handler(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            calls: list[str] = []
            args = run.build_parser().parse_args([
                "--project-dir", str(root), "--stages", "replay,track_f_fixed",
                "--max-total-hours", "0.000027",
            ])

            def handler(stage: str):
                return lambda _context: calls.append(stage) or []

            clock_values = iter((0.0, 0.0, 0.01, 0.02, 0.03, 0.05, 0.11, 0.12))
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()), \
                    mock.patch.object(run.time, "perf_counter", side_effect=lambda: next(clock_values)), \
                    mock.patch.object(run, "_write_stage_manifest", return_value=(root.resolve() / "runs" / "NTL-R10" / "run-000" / "manifests" / "fake.manifest.json", "d" * 64)):
                with self.assertRaisesRegex(TimeoutError, "expired before launching track_f_fixed"):
                    run.run_pipeline(args, stage_handlers={"replay": handler("replay"), "track_f_fixed": handler("track_f_fixed")})
            self.assertEqual(calls, ["replay"])

    def test_skip_completed_stale_attempt_uses_incrementing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            stale_manifest = root / "runs" / "NTL-R10" / "run-000" / "manifests" / "replay.manifest.json"
            stale_manifest.parent.mkdir(parents=True, exist_ok=True)
            stale_manifest.write_text('{"status":"INCOMPLETE"}', encoding="utf-8")
            args = run.build_parser().parse_args([
                "--project-dir", str(root), "--stages", "replay", "--skip-completed",
            ])
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()), \
                    mock.patch.object(run, "_write_stage_manifest", return_value=(root.resolve() / "runs" / "NTL-R10" / "run-001" / "manifests" / "fake.manifest.json", "e" * 64)):
                result = run.run_pipeline(args, stage_handlers={"replay": lambda _context: []})
            self.assertEqual(run._resolve_options(args).runs_dir, pathlib.Path("runs/NTL-R10/run-001"))
            self.assertEqual(result["stages"][0]["stage"], "replay")
            self.assertTrue((root / "runs" / "NTL-R10" / "run-001" / "resource_ledger.json").is_file())

    def test_skip_completed_hydrates_and_pins_verified_upstream_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            anchors = _synthetic_frames(include_tracks=False)[:5]

            def replay(context: run.RunContext) -> list[pathlib.Path]:
                outputs: list[pathlib.Path] = []
                for frame in anchors:
                    value = frame.copy()
                    value["scope_tag"] = contracts.SCOPE_TAG
                    value["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
                    for fold in range(5):
                        path = context.oof_path(str(value["model"].iloc[0]), evaluate.PRIMARY_SEED, fold)
                        run._write_dataframe_immutable(path, value.loc[value["fold"].eq(fold)].reset_index(drop=True), project_root=context.root)
                        outputs.append(path)
                outputs.append(context.write_diagnostic("replay_diagnostics", {"status": "TEST"}))
                return outputs

            args = run.build_parser().parse_args(["--project-dir", str(root), "--stages", "replay"])
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()):
                first = run.run_pipeline(args, stage_handlers={"replay": replay})
            self.assertEqual(first["stages"][0]["status"], "COMPLETE")

            def track_f_fixed(context: run.RunContext) -> list[pathlib.Path]:
                anchor = context.read_oof("r08_Row10_B8", evaluate.PRIMARY_SEED)
                self.assertEqual(len(anchor), 900)
                probabilities = evaluate._probability_columns(anchor)
                outputs = context.save_oof("R10-F01", evaluate.PRIMARY_SEED, probabilities)
                outputs.extend(context.save_oof("R10-F02", evaluate.PRIMARY_SEED, probabilities))
                outputs.append(context.write_diagnostic("track_f_fixed_diagnostics", {"status": "TEST"}))
                return outputs

            resume_args = run.build_parser().parse_args([
                "--project-dir", str(root), "--stages", "track_f_fixed", "--skip-completed",
            ])
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()):
                resumed = run.run_pipeline(resume_args, stage_handlers={"track_f_fixed": track_f_fixed})
            self.assertEqual(resumed["stages"][0]["status"], "COMPLETE")
            current_manifest = json.loads((root / "runs" / "NTL-R10" / "run-001" / "manifests" / "track_f_fixed.manifest.json").read_text(encoding="utf-8"))
            pinned = current_manifest["bindings"]["upstream_stage_manifests"]["replay"]
            self.assertEqual(pinned["path"], "runs/NTL-R10/run-001/manifests/replay.manifest.json")
            self.assertEqual(pinned["sha256"], hashlib.sha256(
                (root / pinned["path"]).read_bytes()).hexdigest())
            replay_one = json.loads((root / pinned["path"]).read_text(encoding="utf-8"))
            self.assertEqual(replay_one["attempt_id"], "run-001")
            self.assertEqual(replay_one["inherited_from_manifest_path"],
                             "runs/NTL-R10/run-000/manifests/replay.manifest.json")

            # Make run-001's requested stage stale; the next rollover must still
            # find replay OOFs whose immutable files remain in run-000.
            fixed_manifest = root / "runs" / "NTL-R10" / "run-001" / "manifests" / "track_f_fixed.manifest.json"
            fixed_manifest.write_text('{"status":"INCOMPLETE"}', encoding="utf-8")
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()):
                third = run.run_pipeline(resume_args, stage_handlers={"track_f_fixed": track_f_fixed})
            self.assertEqual(third["stages"][0]["status"], "COMPLETE")
            replay_two_path = root / "runs" / "NTL-R10" / "run-002" / "manifests" / "replay.manifest.json"
            replay_two = json.loads(replay_two_path.read_text(encoding="utf-8"))
            self.assertEqual(replay_two["attempt_id"], "run-002")
            self.assertEqual(replay_two["inherited_from_manifest_path"],
                             "runs/NTL-R10/run-001/manifests/replay.manifest.json")
            self.assertEqual(replay_two["outputs"][0]["path"].split("/")[2], "run-000")

    def test_evaluator_rejects_copied_run_zero_manifest_in_run_ninety_nine(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            copied = root / "runs" / "NTL-R10" / "run-099" / "manifests" / "replay.manifest.json"
            copied.parent.mkdir(parents=True, exist_ok=True)
            copied.write_text(json.dumps({
                "stage": "replay", "attempt_id": "run-000", "status": "COMPLETE", "outputs": [],
            }), encoding="utf-8")
            lineage = evaluate._load_producer_lineage(
                copied.parent.parent, root, registry_sha256="a" * 64,
                references=_synthetic_references(),
            )
            self.assertEqual(lineage["status"], "INVALID")
            self.assertEqual(lineage["reason"], "attempt_manifest")

    def test_track_f_fixed_binding_includes_fusion_source(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            args = run.build_parser().parse_args(["--project-dir", str(root)])
            options = run._resolve_options(args)
            context = run.RunContext(options, _registry(), "a" * 64, {"environment": {}, "sha256": "b" * 64})
            digest_map = run._implementation_digests(context, "track_f_fixed")
            self.assertIn("src/whatsllm/experiments/r10/track_f_fusion.py", digest_map)

    def test_track_s_s00_is_a_bitwise_copy_of_h00_linear(self) -> None:
        references = _synthetic_references()
        dev = run._stable_rows(references["dev"].copy())
        rng = np.random.default_rng(28)
        source_probabilities = rng.uniform(0.01, 1.0, size=(900, 18))
        source_probabilities /= source_probabilities.sum(axis=1, keepdims=True)
        h00 = pd.DataFrame({"id": dev["id"].astype(str), "model": "R10-H00_linear"})
        for index, label in enumerate(contracts.CANONICAL_LABELS):
            h00[f"prob_{label}"] = source_probabilities[:, index]

        class Context:
            options = SimpleNamespace(seeds=(evaluate.PRIMARY_SEED, evaluate.SECONDARY_SEED))

            def __init__(self) -> None:
                self.saved: dict[tuple[str, int], np.ndarray] = {}
                self.diagnostics: dict[str, Any] = {}
                self.carrier_states: list[contracts.CarrierState] = []

            def ensure_references(self) -> dict[str, pd.DataFrame]:
                return {name: frame.copy() for name, frame in references.items()}

            def optional_allowed(self, _seconds: float) -> bool:
                return False

            def read_oof(self, _model: str, _seed: int) -> pd.DataFrame:
                return h00.copy()

            def fit_rows(self, exclusions: Any) -> pd.DataFrame:
                return references["dev"].loc[~references["dev"]["fold"].astype(int).isin(set(exclusions))].copy()

            def carrier(self, exclusions: Any, *, scope: str, official_only: bool = False) -> tuple[Any, str]:
                official = run._stable_rows(references["dev"].loc[
                    ~references["dev"]["fold"].astype(int).isin(set(exclusions))
                ].copy())
                ids = official["id"].astype(str).tolist()
                prompts = official["prompt_id"].astype(str).tolist()
                if not official_only:
                    external = run._stable_rows(references["p1"].copy())
                    ids.extend(external["id"].astype(str).tolist())
                    prompts.extend(external["prompt_id"].astype(str).tolist())
                state = _carrier_state_for_ids(ids, prompts, scope=scope, exclusions=tuple(sorted(exclusions)))
                self.carrier_states.append(state)
                return state, state.carrier_sha256

            def transform_ids(self, _state: Any, ids: Any) -> np.ndarray:
                return np.zeros((len(ids), 296), dtype=np.float64)

            def save_oof(self, model: str, seed: int, values: Any) -> list[pathlib.Path]:
                self.saved[(model, seed)] = np.asarray(values).copy()
                return []

            def write_diagnostic(self, name: str, payload: Any) -> pathlib.Path:
                self.diagnostics[name] = payload
                return pathlib.Path("track_s_diagnostics.json")

        context = Context()

        def outer_d2(_context: Context, fold: int) -> tuple[Any, ...]:
            train = references["dev"].loc[references["dev"]["fold"].astype(int).ne(fold)].copy()
            valid = references["dev"].loc[references["dev"]["fold"].astype(int).eq(fold)].copy()
            state = _carrier_state_for_ids(train["id"].astype(str).tolist(), train["prompt_id"].astype(str).tolist(),
                                           exclusions=(fold,))
            return train, valid, state, state.carrier_sha256, np.zeros((len(train), 296)), np.zeros((len(valid), 296))

        def fake_fit(z: Any, labels: Any, sources: Any, ids: Any, arm: str, **_kwargs: Any) -> Any:
            return SimpleNamespace(model_id=arm, parameter_count=1, fit_ids=tuple(ids),
                                   carrier_fit_ids=tuple(ids), weighted_loss=0.0, branch_weight_mass={})

        with mock.patch.object(run, "_outer_d2", side_effect=outer_d2), \
                mock.patch.object(run.track_s_domain, "fit_track_s_arm", side_effect=fake_fit), \
                mock.patch.object(run.track_s_domain, "predict_track_s", side_effect=lambda model, z: np.full((len(z), 18), 1.0 / 18.0)):
            run._write_track_s(context)
        self.assertTrue(context.carrier_states)
        self.assertTrue(all(isinstance(state, contracts.CarrierState) for state in context.carrier_states))
        self.assertTrue(all(not hasattr(state, "fit_ids") for state in context.carrier_states))
        for seed in context.options.seeds:
            np.testing.assert_array_equal(context.saved[("R10-S00", seed)], source_probabilities)

    def test_aggregate_outputs_have_required_metrics_and_confusion_axes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            diagnostics = {
                "track_p_diagnostics": {
                    "folds": {
                        str(fold): {
                            "P01": {
                                "edges": [{"edge": [0, 1], "group": "group_0", "train_rows": 100,
                                           "class_i_rows": 50, "class_j_rows": 50, "kish_ess_rows": 90.0,
                                           "kish_ess_source_qualified_prompts": 40.0, "heldout_true_pair_rows": 20,
                                           "heldout_binary_balanced_accuracy": 0.6, "heldout_binary_auc": 0.7,
                                           "within_group_false_positives": 2, "weighted_coupling_residual_rms": 0.1}],
                                "parameter_count": 10, "training_rows": 500, "heldout_rows": 180,
                                "triangles": {"triangle_count": 74, "unweighted_rms": 0.2, "weighted_rms": 0.1},
                                "weighted_coupling_residual_rms_by_group": {name: 0.1 for name in contracts.GROUP_INDICES},
                                "within_group_false_positives": 2,
                            },
                        }
                        for fold in range(5)
                    },
                    "rerank_diagnostics": {"rows": 900, "top3_oracle_coverage_rate": 0.6,
                                            "active_rerank_fraction": 0.2, "out_of_set_fallback_rate": 0.01,
                                            "rescues_vs_p0": 4, "losses_vs_p0": 2},
                }
            }
            result = evaluate.evaluate_oof_frames(
                _synthetic_frames(), registry=_registry(), project_root=root,
                runs_dir=root / "runs" / "NTL-R10", research_dir=root / "research" / "NTL-R10",
                diagnostics=diagnostics,
            )
            output = root / "research" / "NTL-R10"
            metrics = pd.read_csv(output / "metrics.csv")
            row10 = metrics.loc[metrics["model"].eq("r08_Row10_B8")].iloc[0]
            self.assertEqual(int(row10["hits"]), 411)
            for name in ("balanced_accuracy_18", "six_family_accuracy", "mapped_group_accuracy",
                         "sum_prob_group_accuracy", "three_group_macro_recall", "macro_f1",
                         "multi_class_log_loss", "within_group_errors", "cross_group_errors",
                         "within_family_errors", "cross_family_errors", "per_fold_hits", "per_fold_ba",
                         "per_fold_ll", "top3_oracle_acc", "top5_oracle_acc", "directional_targets",
                         "length_quartiles", "scope_tag", "submission_clearance"):
                self.assertIn(name, metrics.columns)
            self.assertEqual(len(pd.read_csv(output / "per_class.csv").query("model == 'r08_Row10_B8'")), 18)
            groups = json.loads((output / "group_confusion.json").read_text(encoding="utf-8"))
            h02 = groups[f"R10-H02_cond|seed={evaluate.PRIMARY_SEED}"]
            self.assertEqual(len(h02["mapped_group"]["matrix"]), 3)
            self.assertEqual(len(h02["sum_prob_group"]["matrix"]), 3)
            self.assertEqual(len(h02["router_group"]["matrix"]), 3)
            self.assertEqual(len(h02["six_family"]["matrix"]), 6)
            pair = json.loads((output / "pair_diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(pair["models"]["P01"]["edges"][0]["heldout_true_pair_rows_total"], 100)
            rerank = json.loads((output / "rerank_diagnostics.json").read_text(encoding="utf-8"))
            self.assertEqual(rerank["rescues_vs_p0"], 4)
            ablation = json.loads((output / "mechanism_ablation.json").read_text(encoding="utf-8"))
            self.assertIn("H00", ablation["parameter_qualifications"])
            self.assertIn("H02", ablation["parameter_qualifications"])
            self.assertIn("H04_cond", ablation["parameter_qualifications"])
            report = result["report"]
            self.assertEqual(report["aggregate_sha256"]["research/NTL-R10/metrics.csv"],
                             hashlib.sha256((output / "metrics.csv").read_bytes()).hexdigest())

    def test_synthetic_staged_run_with_carrier_track_s_f03_and_eval_resume(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = pathlib.Path(directory)
            _write_registry(root)
            frames = _synthetic_frames()
            stage_models = {
                "replay": {"ref_7g", "ref_B8", "ref_C9", "r08_Row10_B8", "r08_Row06_B8"},
                "track_f_fixed": {"R10-F01", "R10-F02"},
                "track_h": {str(frame["model"].iloc[0]) for frame in frames
                             if str(frame["model"].iloc[0]).startswith("R10-H")},
                "track_p": {"R10-P01", "R10-P02", "R10-P02_uniform", "R10-P02_mean", "R10-P03"},
                "track_s": {"R10-S00", "R10-S00_cap", "R10-S01", "R10-S02", "R10-S02_full"},
                "track_f_nested": {"R10-F03", "R10-F03_B0", "R10-F03_fixed"},
            }

            external_p1 = tuple(f"p1-ext-{index:04d}" for index in range(2466))
            external_p2 = tuple(f"p2-ext-{index:04d}" for index in range(767))
            carrier_states_seen: list[contracts.CarrierState] = []

            def carrier_for_test(context: run.RunContext, exclusions: Any, *, scope: str = "outer",
                                 official_only: bool = False) -> tuple[contracts.CarrierState, str]:
                excluded = tuple(sorted(int(value) for value in exclusions))
                refs = context.ensure_references()
                official = run._stable_rows(refs["dev"].loc[
                    ~refs["dev"]["fold"].astype(int).isin(set(excluded))
                ].copy())
                ids = official["id"].astype(str).tolist()
                prompts = official["prompt_id"].astype(str).tolist()
                if not official_only:
                    p1 = run._stable_rows(refs["p1"].copy())
                    ids.extend(p1["id"].astype(str).tolist())
                    prompts.extend(p1["prompt_id"].astype(str).tolist())
                state = _carrier_state_for_ids(ids, prompts, scope=scope, exclusions=excluded)
                carrier_states_seen.append(state)
                return state, state.carrier_sha256

            def f03_fitters_for_test(context: run.RunContext) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
                rngs = [np.random.default_rng(310 + index) for index in range(3)]
                dev = run._stable_rows(context.ensure_references()["dev"].copy())
                label_indices = np.asarray([contracts.LABEL_TO_INDEX[str(value)] for value in dev["label"]], dtype=np.int64)
                base_features = np.eye(18, 6, dtype=np.float64)[label_indices]
                feature_sets = {
                    voter: base_features + rng.normal(0.0, 0.15 + index * 0.04, size=base_features.shape)
                    for index, (voter, rng) in enumerate(zip(run.track_f_fusion.VOTERS, rngs, strict=True))
                }

                class SyntheticSplitFitter:
                    def __init__(self, voter: str) -> None:
                        self.voter = voter
                        self.runner_context = context

                    def fit(self, train_features: np.ndarray, train_labels: np.ndarray, *, row_ids: Any,
                            prompt_ids: Any, context: Any) -> Any:
                        exclusions = tuple(sorted(int(value) for value in context["excluded_folds"]))
                        state = None
                        carrier_digest = None
                        if self.voter != run.track_f_fusion.VOTERS[0]:
                            state, carrier_digest = self.runner_context.carrier(exclusions, scope=context["scope"])
                            if not isinstance(state, contracts.CarrierState) or hasattr(state, "fit_ids"):
                                raise AssertionError("Fresh carrier must use the production CarrierState contract")
                        config = hashlib.sha256(
                            f"{self.voter}|{context['scope']}|{exclusions}".encode("utf-8")
                        ).hexdigest()
                        seed_children = ()
                        child_seeds = ()
                        if self.voter == run.track_f_fusion.VOTERS[2]:
                            seed_children = tuple(hashlib.sha256(f"h02-child-{seed}".encode()).hexdigest()
                                                  for seed in (20261207, 20261208))
                            child_seeds = (20261207, 20261208)
                        centroids = np.vstack([
                            np.asarray(train_features)[train_labels == label].mean(axis=0)
                            for label in range(18)
                        ])
                        model_digest = hashlib.sha256(
                            f"{self.voter}|{context['scope']}|{exclusions}|{len(train_features)}".encode()
                            + np.ascontiguousarray(centroids, dtype=np.float64).tobytes()
                        ).hexdigest()
                        return run.track_f_fusion.SplitFitArtifact(
                            model={"state": state, "centroids": centroids}, model_sha256=model_digest,
                            fitter_code_sha256=hashlib.sha256(f"fitter-{self.voter}".encode()).hexdigest(),
                            config_sha256=config, carrier_sha256=carrier_digest,
                            seed_child_sha256=seed_children, seed_child_seeds=child_seeds,
                            fit_ids=tuple(str(value) for value in row_ids),
                            external_fit_ids=(*external_p1, *external_p2),
                            external_fit_ids_by_source={"p1": external_p1, "p2": external_p2},
                        )

                    def predict(self, artifact: Any, target_features: np.ndarray, *, row_ids: Any,
                                prompt_ids: Any, context: Any) -> np.ndarray:
                        state = artifact.model["state"]
                        if state is not None and (not isinstance(state, contracts.CarrierState) or hasattr(state, "fit_ids")):
                            raise AssertionError("Nested voter lost the production CarrierState contract")
                        logits = np.asarray(target_features, dtype=np.float64) @ artifact.model["centroids"].T * 6.0
                        return run.track_f_fusion._softmax(logits)

                return feature_sets, {voter: SyntheticSplitFitter(voter) for voter in run.track_f_fusion.VOTERS}

            def stage_handler(stage: str):
                def write(context: run.RunContext) -> list[pathlib.Path]:
                    if stage == "eval":
                        return list(run._run_eval(context))
                    if stage == "track_s":
                        return list(run._write_track_s(context))
                    if stage == "track_f_nested":
                        context.replay = {"status": "SYNTHETIC_TEST_REPLAY"}
                        return list(run._write_track_f_nested(context))
                    paths: list[pathlib.Path] = []
                    if stage in stage_models:
                        selected = [frame.copy() for frame in frames if str(frame["model"].iloc[0]) in stage_models[stage]]
                        for frame in selected:
                            frame["scope_tag"] = contracts.SCOPE_TAG
                            frame["submission_clearance"] = contracts.SUBMISSION_CLEARANCE
                            model = str(frame["model"].iloc[0])
                            seed = int(frame["seed"].iloc[0])
                            for fold in range(5):
                                path = context.oof_path(model, seed, fold)
                                run._write_dataframe_immutable(path, frame.loc[frame["fold"].eq(fold)].reset_index(drop=True), project_root=context.root)
                                paths.append(path)
                    diagnostics = {
                        "replay": "replay_diagnostics",
                        "track_f_fixed": "track_f_fixed_diagnostics",
                        "track_h": "track_h_diagnostics",
                        "track_p": "track_p_diagnostics",
                        "track_s": "track_s_diagnostics",
                        "track_f_nested": "track_f_nested_dag",
                    }.get(stage)
                    if diagnostics == "track_p_diagnostics":
                        payload = {"folds": {}, "rerank_diagnostics": {
                            "top3_oracle_coverage_rate": 0.6, "active_rerank_fraction": 0.2,
                            "out_of_set_fallback_rate": 0.01, "rescues_vs_p0": 4, "losses_vs_p0": 2,
                        }}
                    else:
                        payload = {"status": "SYNTHETIC_TEST", "folds": {}}
                    if diagnostics:
                        paths.append(context.write_diagnostic(diagnostics, payload))
                    return paths
                return write

            handlers = {stage: stage_handler(stage) for stage in run.STAGE_ORDER if stage != "bench"}
            args = run.build_parser().parse_args([
                "--project-dir", str(root), "--stages",
                "replay,track_f_fixed,track_h,track_p,track_s,track_f_nested,eval",
            ])
            cache_dir = root / "runs" / "NTL-R07" / "frozen_embeddings_v2"
            cache_dir.mkdir(parents=True, exist_ok=True)
            (cache_dir / "row_index.parquet").write_bytes(b"synthetic-row-index")
            for name in contracts.BACKBONE_ORDER:
                (cache_dir / f"{name}.npy").write_bytes(name.encode("utf-8"))
            def test_transform(_context: run.RunContext, _state: contracts.CarrierState, row_ids: Any) -> np.ndarray:
                return np.zeros((len(row_ids), 296), dtype=np.float64)

            def test_s_fit(z: Any, labels: Any, sources: Any, ids: Any, arm: str, **kwargs: Any) -> Any:
                carrier_ids = tuple(str(value) for value in kwargs["carrier_fit_ids"])
                self.assertTrue(carrier_ids)
                return SimpleNamespace(
                    model_id=arm, parameter_count=1, fit_ids=tuple(str(value) for value in ids),
                    carrier_fit_ids=carrier_ids, weighted_loss=0.0, branch_weight_mass={},
                )

            test_s_predict = lambda _model, z: np.full((len(z), 18), 1.0 / 18.0, dtype=np.float64)
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()), \
                    mock.patch.object(run.RunContext, "carrier", new=carrier_for_test), \
                    mock.patch.object(run.RunContext, "transform_ids", new=test_transform), \
                    mock.patch.object(run.RunContext, "optional_allowed", return_value=False), \
                    mock.patch.object(run.track_s_domain, "fit_track_s_arm", side_effect=test_s_fit), \
                    mock.patch.object(run.track_s_domain, "predict_track_s", side_effect=test_s_predict), \
                    mock.patch.object(run, "build_f03_fitters", side_effect=f03_fitters_for_test):
                first = run.run_pipeline(args, stage_handlers=handlers)
            self.assertGreater(len(carrier_states_seen), 0)
            self.assertTrue(all(isinstance(state, contracts.CarrierState) for state in carrier_states_seen))
            self.assertTrue(all(not hasattr(state, "fit_ids") for state in carrier_states_seen))
            self.assertEqual([item["stage"] for item in first["stages"]],
                             ["replay", "track_f_fixed", "track_h", "track_p", "track_s", "track_f_nested", "eval"])
            self.assertTrue(all(item["row_level_oof_emitted"] for item in first["stages"][:-1]))
            self.assertFalse(first["stages"][-1]["row_level_oof_emitted"])
            output = root / "research" / "NTL-R10" / "run-000"
            names = ("metrics.csv", "group_confusion.json", "pair_diagnostics.json", "rerank_diagnostics.json",
                     "report.json", "CANDIDATES.json")
            before = {name: (output / name).read_bytes() for name in names}
            resumed_args = run.build_parser().parse_args([
                "--project-dir", str(root), "--stages", "eval", "--skip-completed",
            ])
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()):
                resumed = run.run_pipeline(resumed_args, stage_handlers=handlers)
            self.assertEqual(resumed["stages"][0]["status"], "SKIPPED_COMPLETE")
            after = {name: (output / name).read_bytes() for name in names}
            self.assertEqual(before, after)
            ledger = (root / "runs" / "NTL-R10" / "run-000" / "resource_ledger.json").read_text(encoding="utf-8")
            self.assertNotIn("/home/", ledger)
            self.assertNotIn("/Users/", ledger)
            stray = root / "runs" / "NTL-R10" / "run-000" / "oof" / "Rogue" / f"seed-{evaluate.PRIMARY_SEED}" / "fold-0.parquet"
            stray.parent.mkdir(parents=True, exist_ok=True)
            _synthetic_frame("Rogue").loc[lambda frame: frame["fold"].eq(0)].to_parquet(stray, index=False)
            with mock.patch.object(run.contracts, "verify_split_and_admission_r10", return_value=_synthetic_references()):
                with self.assertRaisesRegex(ValueError, "unbound or missing OOF"):
                    evaluate.run_evaluation(
                        root, runs_dir="runs/NTL-R10/run-000", research_dir="research/NTL-R10/run-000",
                        registry_path=evaluate.default_registry_path(root),
                    )

    def test_all_f03_predictors_return_fp64_unit_probabilities(self) -> None:
        import torch
        from whatsllm.experiments.r08 import mixer as r08_mixer
        from whatsllm.experiments.r09 import track_c_generative as r09_track_c

        references = _synthetic_references()
        dev = run._stable_rows(references["dev"].copy())
        targets = dev.loc[dev["fold"].astype(int).eq(0)].reset_index(drop=True)
        row_ids = targets["id"].astype(str).tolist()
        prompt_ids = targets["prompt_id"].astype(str).tolist()
        row_positions = {str(row_id): index for index, row_id in enumerate(dev["id"].astype(str))}
        generator = torch.Generator(device="cpu").manual_seed(430)
        logits = torch.randn((len(row_ids), 18), generator=generator, dtype=torch.float32) * 3.0
        fp32_probabilities = torch.softmax(logits, dim=-1)
        self.assertGreater(float(torch.max(torch.abs(fp32_probabilities.sum(dim=1) - 1.0))), 1e-8)
        fp32_array = fp32_probabilities.cpu().numpy()

        class PredictionContext:
            def __init__(self) -> None:
                self.row_positions = row_positions

            def ensure_references(self) -> dict[str, pd.DataFrame]:
                return {name: frame.copy() for name, frame in references.items()}

            def ensure_cache(self) -> dict[str, Any]:
                return {"arrays": {name: np.zeros((900, 1), dtype=np.float32)
                                   for name in contracts.BACKBONE_ORDER}}

            def transform_ids(self, _state: Any, ids: Any) -> np.ndarray:
                return np.zeros((len(ids), 296), dtype=np.float64)

        prediction_context = PredictionContext()

        class FakeRow10Model:
            def __init__(self, values: Any = logits) -> None:
                self.values = values

            def eval(self) -> None:
                return None

            def __call__(self, _features: Any, *, operator_fn: Any) -> tuple[Any, None]:
                return self.values, None

        row10 = run._FreshRow10Fitter(prediction_context, run.track_f_fusion.VOTERS[0])
        row10_artifact = SimpleNamespace(model=(FakeRow10Model(), object(), object(), "a" * 64))
        with mock.patch.object(r08_mixer, "transform_mixer_atoms", return_value=np.zeros((len(row_ids), 1))), \
                mock.patch.object(r08_mixer, "_to_tensors", side_effect=lambda value, _device: value):
            row10_probs = row10.predict(
                row10_artifact, np.zeros((len(row_ids), 1)), row_ids=row_ids, prompt_ids=prompt_ids,
                context={"target_fold": 0},
            )
        bad_logits = logits.clone()
        bad_logits[0, 0] = float("-inf")
        bad_row10_artifact = SimpleNamespace(model=(FakeRow10Model(bad_logits), object(), object(), "c" * 64))
        with mock.patch.object(r08_mixer, "transform_mixer_atoms", return_value=np.zeros((len(row_ids), 1))), \
                mock.patch.object(r08_mixer, "_to_tensors", side_effect=lambda value, _device: value), \
                mock.patch.object(torch, "softmax", side_effect=AssertionError("softmax called before validation")):
            with self.assertRaisesRegex(ValueError, "fresh_R08_Row10_standalone produced nonfinite logits"):
                row10.predict(
                    bad_row10_artifact, np.zeros((len(row_ids), 1)), row_ids=row_ids, prompt_ids=prompt_ids,
                    context={"target_fold": 0},
                )

        class FakeProjection:
            carrier = object()

            class FakePCA:
                def transform(self, values: np.ndarray) -> np.ndarray:
                    return values

            pca = FakePCA()

        c02 = run._FreshC02Fitter(prediction_context, run.track_f_fusion.VOTERS[1])
        c02_artifact = SimpleNamespace(model=(object(), FakeProjection(), "b" * 64))
        with mock.patch.object(r09_track_c, "_uniform_carrier_fp64", return_value=np.zeros((len(row_ids), 1))), \
                mock.patch.object(r09_track_c, "predict_track_c_model",
                                  return_value={"R09-C02": (None, fp32_array)}):
            c02_probs = c02.predict(
                c02_artifact, np.zeros((len(row_ids), 1)), row_ids=row_ids, prompt_ids=prompt_ids,
                context={"target_fold": 0},
            )

        class FakeFiniteExpert:
            def forward_details(self, values: Any) -> tuple[Any, list[Any], list[Any], None]:
                return (torch.zeros((len(values), 3), dtype=torch.float64),
                        [torch.zeros((len(values), 6), dtype=torch.float64) for _ in range(3)],
                        [None, None, None], None)

        partition = tuple((f"g{index}", tuple(range(index * 6, (index + 1) * 6))) for index in range(3))
        fit = SimpleNamespace(members=(FakeFiniteExpert(), FakeFiniteExpert()), arm="R10-H02", partition=partition)
        h02_artifact = SimpleNamespace(model={"fit": fit, "cache": {}, "state": object()})
        h02 = run._FreshH02Fitter(prediction_context, run.track_f_fusion.VOTERS[2])
        with mock.patch.object(run.track_h_experts, "_one_model_prediction",
                               side_effect=lambda *_args: (fp32_array, None, {})):
            h02_probs = h02.predict(
                h02_artifact, np.zeros((len(row_ids), 1)), row_ids=row_ids, prompt_ids=prompt_ids,
                context={"target_fold": 0, "excluded_folds": [0], "scope": "outer"},
            )

        class FakeNonfiniteExpert:
            def forward_details(self, values: Any) -> tuple[Any, list[Any], list[Any], None]:
                router = torch.zeros((len(values), 3), dtype=torch.float64)
                router[0, 0] = float("-inf")
                return (
                    router,
                    [torch.zeros((len(values), 6), dtype=torch.float64) for _ in range(3)],
                    [None, None, None],
                    None,
                )

        bad_h02_fit = SimpleNamespace(members=(FakeNonfiniteExpert(),), arm="R10-H02", partition=partition)
        bad_h02_artifact = SimpleNamespace(model={"fit": bad_h02_fit, "cache": {}, "state": object()})
        with mock.patch.object(run.track_h_experts, "_softmax",
                               side_effect=AssertionError("softmax called before validation")):
            with self.assertRaisesRegex(ValueError, "fresh_H02_standalone produced nonfinite logits"):
                h02.predict(
                    bad_h02_artifact, np.zeros((len(row_ids), 1)), row_ids=row_ids, prompt_ids=prompt_ids,
                    context={"target_fold": 0, "excluded_folds": [0], "scope": "outer"},
                )

        for name, probabilities in (("Row10", row10_probs), ("C02", c02_probs), ("H02", h02_probs)):
            self.assertEqual(probabilities.dtype, np.dtype(np.float64), name)
            self.assertLessEqual(float(np.max(np.abs(probabilities.sum(axis=1, dtype=np.float64) - 1.0))), 1e-12, name)
            validated = run.track_f_fusion._normalize_leaf_probabilities(probabilities, name=f"{name} regression")
            self.assertEqual(validated.dtype, np.dtype(np.float64), name)
        with self.assertRaisesRegex(ValueError, "normalization tolerance"):
            run._ensure_fp64_unit_probs(np.full((1, 18), 0.1), name="malformed fixture")

    def test_fresh_h02_predicts_once_and_rejects_nonfinite_router_or_expert_logits(self) -> None:
        import torch

        references = _synthetic_references()
        dev = run._stable_rows(references["dev"].copy())
        targets = dev.loc[dev["fold"].astype(int).eq(0)].reset_index(drop=True)
        row_ids = targets["id"].astype(str).tolist()
        prompt_ids = targets["prompt_id"].astype(str).tolist()

        class PredictionContext:
            def ensure_references(self) -> dict[str, pd.DataFrame]:
                return {name: frame.copy() for name, frame in references.items()}

            def transform_ids(self, _state: Any, ids: Any) -> np.ndarray:
                return np.zeros((len(ids), 296), dtype=np.float64)

        prediction_context = PredictionContext()
        partition = tuple((f"g{index}", tuple(range(index * 6, (index + 1) * 6))) for index in range(3))

        class StatefulExpert:
            def __init__(self, *, bad_call: int | None = None, bad_kind: str | None = None) -> None:
                self.calls = 0
                self.bad_call = bad_call
                self.bad_kind = bad_kind

            def forward_details(self, values: Any) -> tuple[Any, list[Any], list[Any], None]:
                self.calls += 1
                router = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float64).repeat(len(values), 1)
                local = [
                    torch.tensor([[0.0, 0.1, 0.2, 0.3, 0.4, 0.5]], dtype=torch.float64).repeat(len(values), 1)
                    for _ in range(3)
                ]
                if self.calls == self.bad_call:
                    if self.bad_kind == "router":
                        router[0, 0] = float("-inf")
                    elif self.bad_kind == "expert":
                        local[1][0, 2] = float("-inf")
                return router, local, [None, None, None], None

        def predict(member: StatefulExpert) -> np.ndarray:
            fit = SimpleNamespace(members=(member,), arm="R10-H02", partition=partition)
            artifact = SimpleNamespace(model={"fit": fit, "cache": {}, "state": object()})
            fitter = run._FreshH02Fitter(prediction_context, run.track_f_fusion.VOTERS[2])
            return fitter.predict(
                artifact, np.zeros((len(row_ids), 296)), row_ids=row_ids, prompt_ids=prompt_ids,
                context={"target_fold": 0, "excluded_folds": [0], "scope": "outer"},
            )

        for kind in ("router", "expert"):
            member = StatefulExpert(bad_call=1, bad_kind=kind)
            with mock.patch.object(run.track_h_experts, "_softmax",
                                   side_effect=AssertionError("softmax called before validation")) as softmax:
                with self.assertRaisesRegex(ValueError, "fresh_H02_standalone produced nonfinite logits"):
                    predict(member)
            self.assertEqual(member.calls, 1, kind)
            softmax.assert_not_called()

        for kind in ("router", "expert"):
            member = StatefulExpert(bad_call=2, bad_kind=kind)
            probabilities = predict(member)
            self.assertEqual(member.calls, 1, kind)
            self.assertTrue(np.isfinite(probabilities).all(), kind)
            self.assertLessEqual(
                float(np.max(np.abs(probabilities.sum(axis=1, dtype=np.float64) - 1.0))), 1e-12, kind
            )

    def test_f03_fit_predict_boundaries_ignore_heldout_labels_and_features(self) -> None:
        import torch

        class ArrayValue:
            def __init__(self, value: np.ndarray):
                self.value = value

            def detach(self) -> "ArrayValue":
                return self

            def cpu(self) -> "ArrayValue":
                return self

            def numpy(self) -> np.ndarray:
                return self.value

        class FitContext:
            def __init__(self, frame: pd.DataFrame, features: np.ndarray, raw_features: np.ndarray):
                self.refs = _synthetic_references()
                self.refs["dev"] = frame.copy()
                self.features = np.asarray(features, dtype=np.float64).copy()
                all_rows = pd.concat([self.refs["dev"], self.refs["p1"], self.refs["p2"]], ignore_index=True, sort=False)
                self.ids = all_rows["id"].astype(str).tolist()
                self.position = {value: index for index, value in enumerate(self.ids)}
                self.row_positions = self.position
                self.state = SimpleNamespace(fit_ids=tuple(self.ids))
                raw = np.asarray(raw_features, dtype=np.float64)
                self.cache = {
                    "row_index_identity": pd.DataFrame({"id": self.ids}),
                    "arrays": {name: raw.copy() for name in contracts.BACKBONE_ORDER},
                }

            def ensure_references(self) -> dict[str, pd.DataFrame]:
                return {name: frame.copy() for name, frame in self.refs.items()}

            def ensure_cache(self) -> dict[str, Any]:
                return self.cache

            def fit_rows(self, exclusions: Any) -> pd.DataFrame:
                official = self.refs["dev"].loc[~self.refs["dev"]["fold"].isin(set(exclusions))]
                return pd.concat([official, self.refs["p1"], self.refs["p2"]], ignore_index=True, sort=False).reset_index(drop=True)

            def carrier(self, exclusions: Any, *, scope: str, official_only: bool = False) -> tuple[Any, str]:
                return self.state, "a" * 64

            def transform_ids(self, state: Any, row_ids: Any) -> np.ndarray:
                positions = [self.position[str(value)] for value in row_ids]
                output = np.zeros((len(positions), self.features.shape[1]), dtype=np.float64)
                for offset, position in enumerate(positions):
                    if position < 900:
                        output[offset] = self.features[position]
                return output

        base = _synthetic_frame("R10-F03-test", hits=400).drop(
            columns=[*[f"prob_{label}" for label in contracts.CANONICAL_LABELS], *[f"p_{i:02d}" for i in range(18)]]
        )
        base["source_group"] = "official"
        base["prompt_key"] = base["prompt_id"]
        references = _synthetic_references()
        base["text"] = "synthetic"
        rng = np.random.default_rng(21)
        source_features = rng.normal(size=(900, 296)).astype(np.float64)
        raw_features = rng.normal(size=(902, 8)).astype(np.float64)
        train_mask = base["fold"].ne(0).to_numpy()
        train_rows = base.loc[train_mask].reset_index(drop=True)
        train_ids = train_rows["id"].astype(str).tolist()
        train_labels = np.asarray([contracts.LABEL_TO_INDEX[str(value)] for value in train_rows["label"]], dtype=np.int64)
        train_prompts = train_rows["prompt_id"].astype(str).tolist()
        fit_context = {"excluded_folds": [0], "scope": "outer", "fit_code": contracts.exclusion_code((0,), scope="outer")}
        target_rows = base.loc[base["fold"].eq(0)].reset_index(drop=True)
        target_ids = target_rows["id"].astype(str).tolist()
        target_prompts = target_rows["prompt_id"].astype(str).tolist()
        predict_context = {**fit_context, "target_fold": 0}

        label_perturb = base.copy()
        label_perturb.loc[label_perturb["fold"].eq(0), "label"] = contracts.CANONICAL_LABELS[1]
        feature_perturb = source_features.copy()
        feature_perturb[~train_mask] += 10.0
        raw_perturb = raw_features.copy()
        raw_perturb[:180] += 10.0
        contexts = (
            FitContext(base, source_features, raw_features),
            FitContext(label_perturb, source_features, raw_features),
            FitContext(base, feature_perturb, raw_perturb),
        )

        class FakePCA:
            def __init__(self, mean: np.ndarray, components: np.ndarray):
                self.mean_ = mean
                self.components_ = components

            def transform(self, values: np.ndarray) -> np.ndarray:
                return np.asarray(values, dtype=np.float64)[:, :48]

        class FakeScaler:
            def __init__(self, values: np.ndarray):
                self.mean_ = np.asarray(values, dtype=np.float64).mean(axis=0)
                self.scale_ = np.ones_like(self.mean_)

        def build_mixer_carrier(raw: Any, official: np.ndarray, p1: np.ndarray, *, p2_indices: np.ndarray,
                                excluded_fold_indices: np.ndarray, prep_seed: int, **_kwargs: Any) -> Any:
            fit_indices = np.concatenate([official, p1, p2_indices]).astype(np.int64)
            per_backbone = {}
            for name in contracts.BACKBONE_ORDER:
                scaler = FakeScaler(raw[name][fit_indices])
                per_backbone[name] = SimpleNamespace(
                    scaler=scaler, pca=SimpleNamespace(mean_=scaler.mean_, components_=np.eye(8, dtype=np.float64)),
                    diff_scalers={},
                )
            carrier = SimpleNamespace(
                prep_seed=int(prep_seed), fit_row_indices=fit_indices,
                backbones=contracts.BACKBONE_ORDER, per_backbone=per_backbone,
            )
            carrier_holder["carrier"] = carrier
            return carrier

        class FakeModel:
            def state_dict(self) -> dict[str, ArrayValue]:
                return {"weight": ArrayValue(np.asarray([1.0, 2.0], dtype=np.float64))}

        class FakeOperator:
            def __init__(self, _operator: Any):
                pass

            def to(self, _device: str) -> "FakeOperator":
                return self

            def state_dict(self) -> dict[str, ArrayValue]:
                return {"operator": ArrayValue(np.asarray([3.0], dtype=np.float64))}

        fake_moments = SimpleNamespace(class_means=np.zeros((18, 48), dtype=np.float64))
        fake_moments.P = np.eye(48, dtype=np.float64)
        fake_moments.W_star = np.eye(48, dtype=np.float64)
        fake_moments.sigma_c02 = np.ones(48, dtype=np.float64)
        fake_c02_model = SimpleNamespace(covariances=np.eye(48, dtype=np.float64))

        class FakeFiniteHModel:
            def forward_details(self, values: Any) -> tuple[Any, list[Any], list[Any], None]:
                router = torch.zeros((len(values), 3), dtype=torch.float64)
                local = [torch.zeros((len(values), len(indices)), dtype=torch.float64)
                         for indices in contracts.GROUP_INDICES.values()]
                return router, local, [None] * len(local), None

        fake_h_fit = run.track_h_experts.HArmFit(
            arm="R10-H02", members=(FakeFiniteHModel(), FakeFiniteHModel()), seeds=tuple(run.track_h_experts.SEEDS),
            exclusion_folds=(0,), scope="outer", split_code=1,
            partition=tuple((name, tuple(indices)) for name, indices in contracts.GROUP_INDICES.items()),
            train_rows=902, fit_sha256="b" * 64, seed_sha256=("c" * 64, "d" * 64),
            d2_class_mass=tuple([1.0 / 18.0] * 18), d2_source_mass=(),
        )
        carrier_holder: dict[str, Any] = {}
        import whatsllm.experiments.r08.bounded as r08_bounded
        import whatsllm.experiments.r08.mixer as r08_mixer
        import whatsllm.experiments.r09.track_c_generative as r09_track_c

        def project_c(raw: Any, rows: pd.DataFrame, *, official_train_indices: np.ndarray,
                      p1_indices: np.ndarray, p2_indices: np.ndarray, excluded_fold_indices: np.ndarray,
                      d: int, prep_seed: int) -> Any:
            self.assertEqual(d, 48)
            return SimpleNamespace(
                projected=np.zeros((len(rows), 48), dtype=np.float64),
                carrier=SimpleNamespace(), pca=FakePCA(np.zeros(8), np.eye(8)),
                official_train_indices=official_train_indices, p1_indices=p1_indices,
                p2_indices=p2_indices, excluded_fold_indices=excluded_fold_indices,
            )

        with mock.patch.object(r08_mixer, "fit_mixer_carrier", side_effect=build_mixer_carrier), \
                mock.patch.object(r08_mixer, "transform_mixer_atoms", side_effect=lambda _carrier, raw, indices: raw[contracts.BACKBONE_ORDER[0]][indices]), \
                mock.patch.object(r08_mixer, "compose_uniform_carrier", side_effect=lambda atoms: np.tile(atoms[:, :1], (1, 1024))), \
                mock.patch.object(r08_mixer, "fit_predict_mixer_split", side_effect=lambda *_args, **_kwargs: {"model": FakeModel(), "carrier": carrier_holder["carrier"]}), \
                mock.patch.object(r08_bounded, "fit_bounded_scatter", return_value=object()), \
                mock.patch.object(r08_bounded, "fit_bounded_operator", return_value=object()), \
                mock.patch.object(r08_bounded, "BoundedLinearOperatorTorch", FakeOperator), \
                mock.patch.object(r09_track_c, "fit_track_c_projection", side_effect=project_c), \
                mock.patch.object(r09_track_c, "estimate_random_effects_moments", return_value=fake_moments), \
                mock.patch.object(r09_track_c, "fit_track_c_model", return_value=fake_c02_model), \
                mock.patch.object(r09_track_c, "_carrier_parameter_sha256", return_value="e" * 64), \
                mock.patch.object(run.track_h_experts, "fit_h_arm", return_value=fake_h_fit) as fit_h_arm_call, \
                mock.patch.object(run.track_h_experts, "_one_model_prediction",
                                  side_effect=lambda _member, _arm, partition, z: (
                                      np.full((len(z), 18), 1.0 / 18.0),
                                      np.full((len(z), 3), 1.0 / 3.0),
                                      {name: np.full((len(z), len(indices)), 1.0 / len(indices))
                                       for name, indices in partition},
                                  )):
            for voter, fitter_type in zip(run.track_f_fusion.VOTERS,
                                          (run._FreshRow10Fitter, run._FreshC02Fitter, run._FreshH02Fitter), strict=True):
                artifacts = []
                expected_fit_calls = fit_h_arm_call.call_count
                for context in contexts:
                    fitter = fitter_type(context, voter)
                    artifact = fitter.fit(
                        source_features[train_mask], train_labels,
                        row_ids=train_ids, prompt_ids=train_prompts, context=fit_context,
                    )
                    self.assertEqual(set(artifact.external_fit_ids), set(references["p1"]["id"]) | set(references["p2"]["id"]))
                    artifacts.append(artifact)
                    if voter == run.track_f_fusion.VOTERS[2]:
                        expected_fit_calls += 1
                        self.assertEqual(fit_h_arm_call.call_count, expected_fit_calls)
                        first_prediction = fitter.predict(
                            artifact, source_features[~train_mask], row_ids=target_ids,
                            prompt_ids=target_prompts, context=predict_context,
                        )
                        second_prediction = fitter.predict(
                            artifact, source_features[~train_mask], row_ids=target_ids,
                            prompt_ids=target_prompts, context=predict_context,
                        )
                        np.testing.assert_array_equal(first_prediction, second_prediction)
                        self.assertEqual(fit_h_arm_call.call_count, expected_fit_calls)
                self.assertEqual(len({item.model_sha256 for item in artifacts}), 1)
                self.assertEqual(len({item.carrier_sha256 for item in artifacts}), 1)
                for context in contexts:
                    fitter = fitter_type(context, voter)
                    with self.assertRaises(ValueError):
                        fitter._verify_fit_slice(
                            source_features, np.asarray([contracts.LABEL_TO_INDEX[str(value)] for value in base["label"]]),
                            base["id"].astype(str).tolist(), base["prompt_id"].astype(str).tolist(), fit_context,
                        )
                    fitter._verify_prediction_slice(target_ids, target_prompts, predict_context)
    def test_ast_safety_scan(self) -> None:
        for module in (evaluate, run):
            source_path = pathlib.Path(module.__file__)
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
            names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
            attributes = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
            calls = {node.func.id if isinstance(node.func, ast.Name) else node.func.attr
                     for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and (isinstance(node.func, ast.Name) or isinstance(node.func, ast.Attribute))}
            forbidden = {"pickle", "joblib", "unlink", "remove", "rmtree"}
            self.assertFalse(forbidden & names)
            self.assertFalse(forbidden & attributes)
            self.assertFalse(forbidden & calls)
            self.assertNotIn("allow_pickle=True", source_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
