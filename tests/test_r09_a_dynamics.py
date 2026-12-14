from __future__ import annotations

import ast
import contextlib
import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from whatsllm.experiments.r09 import contracts
from whatsllm.experiments.r09 import track_a_dynamics as track_a


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _record(doc_id: str, seed: int, n: int = 9) -> dict[str, object]:
    rng = np.random.Generator(np.random.PCG64(seed))
    values = np.column_stack(
        (
            np.log1p(rng.integers(1, 12, size=n)),
            rng.uniform(0.05, 4.0, size=n),
            rng.uniform(0.2, 3.0, size=n),
            rng.uniform(0.0, 2.0, size=n),
        )
    ).astype(np.float32)
    mask = np.ones(n, dtype=bool)
    if n > 5 and seed % 2:
        mask[n // 2] = False
    types = rng.integers(0, 4, size=n, dtype=np.uint8)
    types[~mask] = 255
    values[~mask] = 0.0
    record: dict[str, object] = {
        "doc_id": doc_id,
        "text": f"synthetic passage {doc_id}",
        "values": values,
        "token_types": types,
        "valid_mask": mask,
        "offsets": np.column_stack((np.arange(n), np.arange(n) + 1)).astype(np.int64),
        "utf8_bytes": 24 + len(doc_id),
        "truncated": bool(seed % 7 == 0),
        "tail_e": rng.normal(0.0, 0.8, size=n).astype(np.float32),
        "tail_q": rng.normal(0.0, 0.4, size=n).astype(np.float32),
        "tail_variance": rng.uniform(0.1, 2.0, size=n).astype(np.float32),
        "tail_information": rng.uniform(0.05, 0.8, size=n).astype(np.float32),
        "a06_features": rng.normal(size=6).astype(np.float64),
    }
    record["tail_e"][~mask] = 0.0  # type: ignore[index]
    record["tail_q"][~mask] = 0.0  # type: ignore[index]
    record["tail_variance"][~mask] = 0.0  # type: ignore[index]
    record["tail_information"][~mask] = 0.0  # type: ignore[index]
    return record


def _synthetic_cv() -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    rows = []
    cache: dict[str, dict[str, object]] = {}
    for fold in range(5):
        for class_index, label in enumerate(contracts.LABELS):
            row_id = f"row-{fold:02d}-{class_index:02d}"
            rows.append(
                {
                    "id": row_id,
                    "prompt_id": f"prompt-{fold:02d}",
                    "fold": fold,
                    "model": label,
                    "source_group": "official",
                }
            )
            cache[row_id] = _record(row_id, 1000 + fold * 23 + class_index, n=8)
    return pd.DataFrame(rows), cache


class _SyntheticTensor:
    def __init__(self, value: object):
        self.value = np.asarray(value)

    def unsqueeze(self, axis: int) -> "_SyntheticTensor":
        self.value = np.expand_dims(self.value, axis=axis)
        return self


class _SyntheticTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    all_special_ids: tuple[int, ...] = ()

    def __init__(self) -> None:
        self.processed: list[str] = []

    def __call__(self, text: str, **_: object) -> dict[str, object]:
        self.processed.append(text)
        return {"input_ids": [3, 4], "offset_mapping": [(0, 1), (1, 2)]}


class _SyntheticModel:
    def __init__(self, model_dtype: str = "torch.float32") -> None:
        self.config = types.SimpleNamespace(max_position_embeddings=16)
        self.model_dtype = model_dtype

    def parameters(self):
        return iter((types.SimpleNamespace(dtype=self.model_dtype),))

    def eval(self) -> "_SyntheticModel":
        return self

    def to(self, _: str) -> "_SyntheticModel":
        return self

    def __call__(self, *, input_ids: _SyntheticTensor, use_cache: bool) -> object:
        n_positions = max(0, len(input_ids.value[0]) - 1)
        return types.SimpleNamespace(logits=np.zeros((1, n_positions, 5), dtype=np.float32))


def _synthetic_extraction_modules(
    model_dtype: str = "torch.float32",
) -> tuple[types.ModuleType, types.ModuleType, _SyntheticTokenizer]:
    tokenizer = _SyntheticTokenizer()

    class _AutoTokenizer:
        @staticmethod
        def from_pretrained(*_: object, **__: object) -> _SyntheticTokenizer:
            return tokenizer

    class _AutoModel:
        @staticmethod
        def from_pretrained(*_: object, **__: object) -> _SyntheticModel:
            return _SyntheticModel(model_dtype)

    fake_torch = types.ModuleType("torch")
    fake_torch.long = object()  # type: ignore[attr-defined]
    fake_torch.as_tensor = lambda value, **_: _SyntheticTensor(value)  # type: ignore[attr-defined]
    fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _AutoTokenizer  # type: ignore[attr-defined]
    fake_transformers.AutoModelForCausalLM = _AutoModel  # type: ignore[attr-defined]
    return fake_torch, fake_transformers, tokenizer


def _synthetic_trajectory(logits: np.ndarray, input_ids: np.ndarray, attention_mask: object, token_types: np.ndarray) -> dict[str, np.ndarray]:
    n = max(0, len(input_ids) - 1)
    values = np.ones((n, 4), dtype=np.float32)
    return {
        "values": values,
        "tail_q": np.zeros(n, dtype=np.float32),
        "tail_variance": np.zeros(n, dtype=np.float32),
        "tail_information": np.zeros(n, dtype=np.float32),
        "token_types": np.asarray(token_types[1:], dtype=np.uint8),
        "valid_mask": np.ones(n, dtype=bool),
    }


class _TickClock:
    def __init__(self, step: float) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        self.value += self.step
        return self.value


class TestAstraA06AnalyticFirst(unittest.TestCase):
    def test_tail_score_is_first_order_temperature_orthogonal_and_tail_sensitive(self) -> None:
        logits = np.asarray([3.4, 1.6, 0.4, -0.3, -1.8], dtype=np.float32)
        component = track_a.conditional_tail_components(logits)
        q = component["q"].astype(np.float64)
        e = component["e"].astype(np.float64)
        h = np.maximum(e - np.sqrt(component["variance"]), 0.0)
        p = component["p"].astype(np.float64)
        self.assertAlmostEqual(float(np.sum(p * q)), 0.0, places=6)
        self.assertAlmostEqual(float(np.sum(p * q * e)), 0.0, places=6)

        epsilon = 1e-3
        plus = track_a.tail_score_expectation_under_tilt(logits, q, logits, epsilon)
        minus = track_a.tail_score_expectation_under_tilt(logits, q, logits, -epsilon)
        temperature_derivative = abs((plus - minus) / (2.0 * epsilon))
        self.assertLessEqual(temperature_derivative, 1e-5)

        trunc_plus = track_a.tail_score_expectation_under_tilt(logits, q, -h, epsilon)
        trunc_minus = track_a.tail_score_expectation_under_tilt(logits, q, -h, -epsilon)
        truncation_derivative = (trunc_plus - trunc_minus) / (2.0 * epsilon)
        self.assertGreater(abs(truncation_derivative), 1e-3)
        self.assertAlmostEqual(truncation_derivative, -float(component["information"]), delta=2e-4)


class TestTrackATrajectories(unittest.TestCase):
    def test_shifted_targets_tie_rank_fp32_entropy_gap_and_mask_holes(self) -> None:
        logits = np.asarray(
            [
                [4.0, 2.0, 2.0, 0.0],
                [0.0, 3.0, 2.0, 1.0],
                [1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 3.0, 2.0],
            ],
            dtype=np.float16,
        )
        input_ids = np.asarray([99, 1, 2, 3, 0], dtype=np.int64)
        types = np.asarray([255, 2, 255, 0, 1], dtype=np.uint8)
        mask = np.asarray([1, 1, 0, 1, 1], dtype=bool)
        got = track_a.extract_token_trajectories_from_logits(logits, input_ids, mask, types)
        self.assertEqual(got["values"].dtype, np.float32)
        self.assertEqual(got["values"].shape, (4, 4))
        np.testing.assert_array_equal(got["valid_mask"], [True, False, False, True])
        self.assertAlmostEqual(float(np.expm1(got["log_rank"][0])), 2.0, places=6)  # target ID 1, tied logits at 2
        self.assertAlmostEqual(float(got["top1_gap"][0]), 2.0, places=6)
        expected_p = np.exp(np.asarray([4.0, 2.0, 2.0, 0.0], dtype=np.float64))
        expected_p /= expected_p.sum()
        expected_entropy = -float(np.sum(expected_p * np.log(expected_p)))
        self.assertAlmostEqual(float(got["entropy"][0]), expected_entropy, delta=2e-6)
        # Position 3 predicts input_ids[4] == 0; it must use row 3.
        row3 = logits[3].astype(np.float32)
        lse = np.max(row3) + np.log(np.exp(row3 - np.max(row3)).sum())
        self.assertAlmostEqual(float(got["surprisal"][3]), float(lse - row3[0]), delta=2e-6)
        self.assertEqual(int(got["token_types"][1]), 255)
        self.assertTrue(np.all(got["values"][1:3] == 0.0))

    def test_empty_single_constant_truncated_and_token_type_cases(self) -> None:
        empty = track_a.extract_token_trajectories_from_logits(np.empty((0, 4)), np.empty(0, dtype=np.int64))
        single = track_a.extract_token_trajectories_from_logits(np.empty((0, 4)), np.asarray([7]))
        self.assertEqual(empty["values"].shape, (0, 4))
        self.assertEqual(single["values"].shape, (0, 4))
        constant = track_a.extract_token_trajectories_from_logits(
            np.zeros((3, 4), dtype=np.float32), np.asarray([8, 1, 2, 3]), token_types=[255, 2, 3, 0]
        )
        np.testing.assert_allclose(constant["entropy"], np.log(4.0), atol=1e-6)
        np.testing.assert_allclose(constant["surprisal"], np.log(4.0), atol=1e-6)
        np.testing.assert_allclose(constant["log_rank"], np.full(3, np.log(2.0), dtype=np.float32), atol=1e-7)
        np.testing.assert_array_equal(constant["top1_gap"], np.zeros(3, dtype=np.float32))
        np.testing.assert_array_equal(constant["tail_variance"], np.zeros(3, dtype=np.float32))
        token_types = track_a.classify_token_types(["?!", "the", "language", "-frag", "é"])
        np.testing.assert_array_equal(token_types, [0, 1, 2, 3, 2])
        record = _record("truncated", 9, n=5)
        record["truncated"] = True
        cutpoints = track_a.fit_quantile_cutpoints([record])
        m0 = track_a.build_m0_features([record], cutpoints)
        self.assertEqual(m0.shape, (1, 52))
        self.assertTrue(np.isfinite(m0).all())
        self.assertEqual(float(m0[0, -1]), 1.0)

    def test_deterministic_joint_record_shuffle_and_direction_reversal(self) -> None:
        first = _record("doc-a", 10, n=8)
        second = _record("doc-b", 11, n=8)
        shuffled = track_a.permute_document_sequences([first, second], 20261207, snapshot_digest="abc")
        reordered = track_a.permute_document_sequences([second, first], 20261207, snapshot_digest="abc")
        by_id = {item["doc_id"]: item for item in shuffled}
        by_id_reordered = {item["doc_id"]: item for item in reordered}
        for doc_id in by_id:
            np.testing.assert_array_equal(by_id[doc_id]["values"], by_id_reordered[doc_id]["values"])
            np.testing.assert_array_equal(by_id[doc_id]["token_types"], by_id_reordered[doc_id]["token_types"])
        frame = pd.DataFrame({"id": ["doc-a", "doc-b"], "trajectory": [first, second]})
        frame_perm = track_a.permute_document_sequences(frame, 20261207, snapshot_digest="abc")
        reordered_frame_perm = track_a.permute_document_sequences(frame.iloc[::-1].reset_index(drop=True), 20261207, snapshot_digest="abc")
        frame_by_id = {row.id: row.trajectory for row in frame_perm.itertuples()}
        reordered_by_id = {row.id: row.trajectory for row in reordered_frame_perm.itertuples()}
        for doc_id in frame_by_id:
            np.testing.assert_array_equal(frame_by_id[doc_id]["values"], reordered_by_id[doc_id]["values"])
        for source, permuted in zip((first, second), shuffled, strict=True):
            valid = source["valid_mask"]
            source_joint = [tuple(row) for row in np.column_stack((source["values"][valid], source["token_types"][valid]))]
            shuffled_joint = [tuple(row) for row in np.column_stack((permuted["values"][valid], permuted["token_types"][valid]))]
            self.assertEqual(sorted(source_joint), sorted(shuffled_joint))
            self.assertEqual(int(valid.sum()), int(permuted["valid_mask"].sum()))
            np.testing.assert_array_equal(source["valid_mask"], permuted["valid_mask"])
            np.testing.assert_array_equal(track_a.m7b_document_summary(source), track_a.m7b_document_summary(permuted))
            self.assertEqual(float(np.max(np.abs(track_a.m7b_document_summary(source) - track_a.m7b_document_summary(permuted)))), 0.0)

        values = np.zeros((4, 4), dtype=np.float32)
        values[:, 0] = [0.1, 0.2, 0.3, 0.4]
        values[:, 1:] = 1.0
        forward = {"values": values, "token_types": np.zeros(4, dtype=np.uint8), "valid_mask": np.ones(4, bool)}
        reverse = {"values": values[::-1].copy(), "token_types": np.zeros(4, dtype=np.uint8), "valid_mask": np.ones(4, bool)}
        cuts = (np.asarray([0.15, 0.25, 0.35], np.float32),) + (np.empty(0, np.float32),) * 3
        f = track_a.build_m1_features(forward, cuts)[:16].reshape(4, 4)
        r = track_a.build_m1_features(reverse, cuts)[:16].reshape(4, 4)
        np.testing.assert_array_equal(f, r.T)

    def test_train_only_cutpoints_scalers_and_sparse_markov_rows(self) -> None:
        train_records = [_record(f"tr-{i}", i + 20, n=8) for i in range(18)]
        train_frame = pd.DataFrame(
            {"id": [r["doc_id"] for r in train_records], "model": [contracts.LABELS[i % 18] for i in range(18)], "source_group": "official"}
        )
        weights = track_a._sample_weights(train_frame)
        preprocessor, _ = track_a.TrackAPreprocessor.fit(train_records, weights, arm="A02", seed=20261207)
        cuts_before = tuple(edge.copy() for edge in preprocessor.cutpoints)
        scaler_before = (preprocessor.m0_scaler.mean_.copy(), preprocessor.m0_scaler.scale_.copy(), preprocessor.feature_scaler.mean_.copy(), preprocessor.feature_scaler.scale_.copy())
        val_records = [_record(f"va-{i}", i + 50, n=8) for i in range(3)]
        changed_val = [dict(item) for item in val_records]
        for item in changed_val:
            item["values"] = np.full_like(item["values"], 77.0)
        preprocessor.transform(val_records)
        preprocessor.transform(changed_val)
        for before, after in zip(cuts_before, preprocessor.cutpoints, strict=True):
            np.testing.assert_array_equal(before, after)
        for before, after in zip(scaler_before, (preprocessor.m0_scaler.mean_, preprocessor.m0_scaler.scale_, preprocessor.feature_scaler.mean_, preprocessor.feature_scaler.scale_), strict=True):
            np.testing.assert_array_equal(before, after)
        self.assertTrue(np.array_equal(preprocessor.length_slice_knots, track_a.fit_length_slice_knots(train_records, weights)))

        cuts = track_a.fit_quantile_cutpoints(train_records, weights)
        tables = track_a.fit_hierarchical_markov(train_records[:1], [contracts.LABELS[0]], [1.0], cuts, smoothing=0.5)
        for table in (tables.pool, tables.family, tables.classes):
            self.assertTrue(np.isfinite(table).all())
            self.assertTrue(np.all(table >= 0.0))
            np.testing.assert_array_equal(table.sum(axis=-1), np.ones(table.shape[:-1], dtype=np.float64))
        self.assertEqual(tables.classes.shape, (18, 4, 4, 4))
        # The validation mutations never enter these fit-only Markov tables.
        tables_repeat = track_a.fit_hierarchical_markov(train_records[:1], [contracts.LABELS[0]], [1.0], cuts, smoothing=0.5)
        np.testing.assert_array_equal(tables.classes, tables_repeat.classes)

        fit_rows = pd.DataFrame(
            {"id": [r["doc_id"] for r in train_records], "model": [contracts.LABELS[i] for i in range(18)], "source_group": "official"}
        )
        val_rows = pd.DataFrame(
            {"id": [r["doc_id"] for r in val_records], "model": list(contracts.LABELS[:3]), "source_group": "official"}
        )
        cache = {r["doc_id"]: r for r in train_records + val_records}
        changed_cache = dict(cache)
        for item in val_records:
            changed = dict(item)
            changed["values"] = np.full_like(item["values"], 50.0)
            changed_cache[item["doc_id"]] = changed
        original_fit = track_a.fit_predict_track_a_split(fit_rows, val_rows, cache, arm="A02", seed=20261207)
        changed_fit = track_a.fit_predict_track_a_split(fit_rows, val_rows, changed_cache, arm="A02", seed=20261207)
        for before, after in zip(original_fit["cutpoints"], changed_fit["cutpoints"], strict=True):
            np.testing.assert_array_equal(before, after)
        np.testing.assert_array_equal(original_fit["preprocessor"].feature_scaler.mean_, changed_fit["preprocessor"].feature_scaler.mean_)
        np.testing.assert_array_equal(original_fit["preprocessor"].feature_scaler.scale_, changed_fit["preprocessor"].feature_scaler.scale_)
        original_markov = track_a.fit_predict_track_a_split(fit_rows, val_rows, cache, arm="A05", seed=20261207, smoothing_grid=(0.5, 1.0))
        changed_markov = track_a.fit_predict_track_a_split(fit_rows, val_rows, changed_cache, arm="A05", seed=20261207, smoothing_grid=(0.5, 1.0))
        np.testing.assert_array_equal(original_markov["tables"].classes, changed_markov["tables"].classes)
        permuted_markov = track_a.fit_predict_track_a_split(fit_rows, val_rows, cache, arm="A05_PERMUTED", seed=20261207, smoothing_grid=(0.5, 1.0))
        self.assertTrue(np.isfinite(permuted_markov["logits"]).all())
        self.assertTrue(np.isin(permuted_markov["smoothing"], (0.5, 1.0)))
        pooled_markov = track_a.fit_predict_track_a_split(fit_rows, val_rows, cache, arm="A05_POOLED", seed=20261207, smoothing_grid=(0.5, 1.0))
        self.assertEqual(original_markov["smoothing"], pooled_markov["smoothing"])
        np.testing.assert_array_equal(pooled_markov["tables"].family[0], pooled_markov["tables"].pool)

    def test_a06_dual_evaluator_combination_and_edge_control(self) -> None:
        qwen = _record("shared-id", 410, n=7)
        smollm = _record("shared-id", 411, n=9)
        qwen["tail_e"] = qwen["values"][:, 1] - qwen["values"][:, 2]
        smollm["tail_e"] = smollm["values"][:, 1] - smollm["values"][:, 2]
        qwen.pop("a06_features")
        smollm.pop("a06_features")
        combined = track_a.combine_evaluator_trajectory_records([qwen], [smollm])
        self.assertEqual(len(combined), 1)
        six = track_a.build_a06_features(combined)
        self.assertEqual(six.shape, (1, 6))
        self.assertTrue(np.isfinite(six).all())
        permuted = track_a.permute_a06_feature_rows(combined, 20261207)
        self.assertEqual(permuted.shape, (1, 6))
        self.assertTrue(np.isfinite(permuted).all())
        self.assertNotEqual(len(qwen["values"]), len(smollm["values"]))

        compact = np.column_stack((qwen["values"], qwen["tail_q"], qwen["tail_variance"], qwen["tail_information"])).astype(np.float32)
        restored = track_a.trajectory_records_from_arrays(
            compact,
            qwen["token_types"].astype(np.uint8),
            qwen["offsets"].astype(np.int64),
            np.asarray([0, len(compact)], dtype=np.int64),
            [{"doc_id": "shared-id", "text_sha256": "a" * 64, "position_count": len(compact), "valid_count": int(qwen["valid_mask"].sum()), "utf8_bytes": 12, "truncated": False}],
        )
        np.testing.assert_allclose(track_a.build_a06_features([qwen])[:, :3], track_a.build_a06_features(restored)[:, :3])

        b8 = np.full((1, 18), 1.0 / 18.0, dtype=np.float64)
        a06_logits = np.arange(18, dtype=np.float64)[None, :]
        overlay_logits, overlay_probs = track_a.overlay_a06_with_b8(b8, a06_logits)
        self.assertEqual(overlay_logits.shape, (1, 18))
        np.testing.assert_allclose(overlay_probs.sum(axis=1), 1.0, atol=1e-12)
        expected = track_a._softmax((8.0 * np.log(b8) + a06_logits) / 9.0)
        np.testing.assert_allclose(overlay_probs, expected, atol=1e-12)

    def test_singleton_batch_parity_all_six_public_arms(self) -> None:
        train_records = [_record(f"train-{i}", 120 + i, n=8) for i in range(36)]
        val_records = [_record(f"val-{i}", 220 + i, n=8) for i in range(18)]
        train = pd.DataFrame(
            {
                "id": [r["doc_id"] for r in train_records], "prompt_id": [f"train-p-{i // 18}" for i in range(36)],
                "fold": [1] * 18 + [2] * 18, "model": [contracts.LABELS[i % 18] for i in range(36)], "source_group": "official",
            }
        )
        val = pd.DataFrame(
            {"id": [r["doc_id"] for r in val_records], "prompt_id": [f"val-p-{i // 18}" for i in range(18)], "fold": 0, "model": list(contracts.LABELS), "source_group": "official"}
        )
        cache = {r["doc_id"]: r for r in train_records + val_records}
        for arm in ("A01", "A02", "A03", "A04", "A05", "A06"):
            result = track_a.fit_predict_track_a_split(train, val, cache, arm=arm, seed=20261207, fold=0, smoothing_grid=(0.5, 1.0))
            batch = result["logits"]
            self.assertEqual(batch.shape, (18, 18))
            if arm in {"A01", "A02", "A03"}:
                self.assertEqual(result["train_features"].shape[1], 242)
            elif arm == "A04":
                self.assertEqual(result["train_features"].shape[1], 318)
            if arm == "A05":
                single = np.vstack(
                    [track_a.hierarchical_markov_logits([cache[row_id]], result["tables"], result["cutpoints"])[0] for row_id in result["val_ids"]]
                )
            elif arm == "A06":
                corr = result["a06_correction"]
                single = np.vstack(
                    [corr.predict_logits(result["logits_a02"][i : i + 1], result["a06_features"][i : i + 1])[0] for i in range(18)]
                )
            else:
                single = np.vstack([result["head"].predict_logits(result["val_features"][i])[0] for i in range(18)])
            self.assertLessEqual(float(np.max(np.abs(batch - single))), 1e-6, arm)

    def test_five_fold_smoke_all_arms_and_ast_safety(self) -> None:
        frame, cache = _synthetic_cv()
        outputs = track_a.run_track_a_cv(frame, cache, arms=("A01", "A02", "A03", "A04", "A05", "A06"), seed=20261207)
        self.assertEqual(set(outputs) - {"g_candidate_bundles"}, {"A01", "A02", "A03", "A04", "A05", "A06"})
        required = {"id", "prompt_id", "fold", "y_true", *(f"prob_{i}" for i in range(18)), *(f"logit_{i}" for i in range(18))}
        for arm, oof in outputs.items():
            if arm == "g_candidate_bundles":
                continue
            self.assertEqual(len(oof), len(frame), arm)
            self.assertTrue(required.issubset(oof.columns), arm)
            probs = oof[[f"prob_{i}" for i in range(18)]].to_numpy()
            logits = oof[[f"logit_{i}" for i in range(18)]].to_numpy()
            self.assertTrue(np.isfinite(probs).all(), arm)
            self.assertTrue(np.isfinite(logits).all(), arm)
            np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-12)

        from whatsllm.experiments.r09 import track_d_convergence

        bundles = outputs["g_candidate_bundles"]
        self.assertEqual(
            {bundle["registry_id"] for bundle in bundles},
            {"R09-A02", "R09-A03", "R09-A04", "R09-A05"},
        )
        self.assertNotIn("R09-A06", {bundle["registry_id"] for bundle in bundles})
        self.assertFalse(next(bundle for bundle in bundles if bundle["registry_id"] == "R09-A03")["eligible"])
        self.assertEqual(next(bundle for bundle in bundles if bundle["registry_id"] == "R09-A02")["shuffled_control_registry_id"], "R09-A03")
        outer_ids = {fold: frame.loc[frame["fold"] == fold, "id"].astype(str).tolist() for fold in range(5)}
        for bundle in bundles:
            graph = bundle["provenance_dag"]
            voter = bundle["provenance_voter"]
            self.assertEqual(graph["schema_version"], "ntl_r09_nested_provenance_v1")
            self.assertEqual(len(bundle["fit_artifacts"]), 15)
            for artifact in bundle["fit_artifacts"].values():
                self.assertRegex(artifact["carrier_sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(artifact["model_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(artifact["producer"], f"r09.track_a_dynamics.{voter.removeprefix('R09-')}")
            self.assertTrue(track_d_convergence.verify_r09_provenance_dag(graph, outer_ids, voters=(voter,)))
            for fold in range(5):
                track_d_convergence._validate_candidate_prediction_digests(bundle, graph, fold)
                self.assertEqual(bundle["inner"][fold]["logits"].shape, (len(frame) - len(outer_ids[fold]), 18))
                self.assertEqual(bundle["outer"][fold]["logits"].shape, (len(outer_ids[fold]), 18))

        source = ROOT / "src/whatsllm/experiments/r09/track_a_dynamics.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        forbidden_imports = {"pickle", "joblib"}
        forbidden_attrs = {"unlink", "remove", "rmtree"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                self.assertFalse(any(alias.name.split(".")[0] in forbidden_imports for alias in node.names))
            elif isinstance(node, ast.ImportFrom):
                self.assertNotIn((node.module or "").split(".")[0], forbidden_imports)
            elif isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, forbidden_attrs)
            elif isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden_attrs | forbidden_imports)

    def test_external_minus_one_rows_stay_training_only_for_all_arms(self) -> None:
        frame, cache = _synthetic_cv()
        external_rows = []
        for index, source in enumerate(("external_p1", "external_p2")):
            row_id = f"external-{index}"
            external_rows.append(
                {
                    "id": row_id,
                    "prompt_id": f"external-prompt-{index}",
                    "fold": -1,
                    "model": contracts.LABELS[index],
                    "source_group": source,
                }
            )
            cache[row_id] = _record(row_id, 9800 + index, n=8)
        mixed = pd.concat((frame, pd.DataFrame(external_rows)), ignore_index=True)
        outputs = track_a.run_track_a_cv(
            mixed,
            cache,
            arms=("A01", "A02", "A03", "A04", "A05", "A06"),
            seed=20261207,
        )
        official_ids = set(frame["id"].astype(str))
        for arm, oof in outputs.items():
            if arm == "g_candidate_bundles":
                continue
            self.assertEqual(len(oof), len(frame), arm)
            self.assertEqual(set(oof["id"].astype(str)), official_ids, arm)
            self.assertEqual(set(oof["fold"].astype(int)), {0, 1, 2, 3, 4}, arm)
        from whatsllm.experiments.r09 import track_d_convergence

        ext_ids = [row["id"] for row in external_rows]
        outer_ids = {fold: frame.loc[frame["fold"] == fold, "id"].astype(str).tolist() for fold in range(5)}
        for bundle in outputs["g_candidate_bundles"]:
            self.assertTrue(
                track_d_convergence.verify_r09_provenance_dag(
                    bundle["provenance_dag"], outer_ids, voters=(bundle["provenance_voter"],), external_fit_ids=ext_ids
                )
            )


class TestReferenceTrajectoryShardStops(unittest.TestCase):
    def _fixture(self, temp_root: str) -> tuple[pathlib.Path, pathlib.Path, pd.DataFrame]:
        root = pathlib.Path(temp_root)
        model_dir = root / "models" / "synthetic-stub"
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text("{}\n", encoding="utf-8")
        output_dir = root / "runs" / "NTL-R09" / "synthetic"
        output_dir.mkdir(parents=True)
        rows = pd.DataFrame(
            {
                "id": [f"extract-{index}" for index in range(5)],
                "text": [f"text{index}" for index in range(5)],
                "source_group": "official",
            }
        )
        return model_dir, output_dir, rows

    def _run_patches(
        self,
        device: str,
        tokenizer_capture: list[_SyntheticTokenizer],
        *,
        model_dtype: str = "torch.float32",
    ):
        fake_torch, fake_transformers, tokenizer = _synthetic_extraction_modules(model_dtype)
        tokenizer_capture.append(tokenizer)
        runtime_device = "cuda:0" if device.startswith("cuda") else "cpu"
        selection = {"device": runtime_device, "physical_gpu": 4 if runtime_device.startswith("cuda") else None}
        return (
            mock.patch.dict(sys.modules, {"torch": fake_torch, "transformers": fake_transformers}),
            mock.patch.object(track_a, "extract_token_trajectories_from_logits", side_effect=_synthetic_trajectory),
            mock.patch.object(contracts, "select_r09_device", return_value=selection),
        )

    def test_mid_pass_time_cap_saves_completed_and_partial_shards(self) -> None:
        tokenizers: list[_SyntheticTokenizer] = []
        with tempfile.TemporaryDirectory(prefix="r09-a-time-cap-") as temp_root:
            model_dir, output_dir, rows = self._fixture(temp_root)
            patches = self._run_patches("cpu", tokenizers)
            with patches[0], patches[1], patches[2]:
                with self.assertRaises(TimeoutError) as caught:
                    track_a.extract_reference_trajectory_cache(
                        model_dir,
                        rows,
                        output_dir,
                        evaluator_name="smollm2-1.7b",
                        device="cpu",
                        max_length=16,
                        project_root=temp_root,
                        time_cap_seconds=0.65,
                        shard_size=2,
                        clock_fn=_TickClock(0.1),
                    )
            error = caught.exception
            self.assertEqual(len(tokenizers[0].processed), 3)
            self.assertEqual(error.status["code"], "CONTENT_STOPPED_SHARD_SAVED")
            shards = error.completed_shards
            self.assertEqual([(item["start_row"], item["end_row"]) for item in shards], [(0, 2), (2, 3)])
            for item in shards:
                manifest = contracts.load_validated_json(
                    item["manifest_path"],
                    "r09_manifest_json",
                    project_root=temp_root,
                    expected_sha256=item["manifest_sha256"],
                )
                arrays = contracts.load_validated_npz(
                    item["cache_path"],
                    "r09_track_a_cache_npz",
                    project_root=temp_root,
                    allow_pickle=False,
                    expected_sha256=item["cache_sha256"],
                )
                self.assertEqual(manifest["schema"], "r09-track-a-trajectory-shard-v1")
                self.assertEqual(manifest["device"], "cpu")
                self.assertEqual(manifest["backend"], "cpu")
                self.assertEqual(manifest["extraction_signature"]["device"], "cpu")
                self.assertEqual(manifest["extraction_signature"]["model_dtype"], "torch.float32")
                self.assertEqual(manifest["extraction_signature"]["max_length"], 16)
                self.assertEqual(manifest["extraction_signature"]["max_tokens"], 16)
                self.assertEqual(len(manifest["rows"]), item["end_row"] - item["start_row"])
                self.assertEqual(arrays["values_fp32"].shape[1], 7)
                self.assertEqual(len(arrays["document_offsets_int64"]), len(manifest["rows"]) + 1)

    def test_mid_pass_contention_stops_at_shard_boundary_after_checkpoint(self) -> None:
        class StopAtFirstShard:
            gpu_id = 4

            def __init__(self) -> None:
                self.calls: list[bool] = []

            def check(self, force: bool = False) -> None:
                self.calls.append(force)
                if len(self.calls) == 2:
                    raise contracts.ComputeContentionError({"gpu_id": 4, "safe": False, "reason": "synthetic stop"})

        monitor = StopAtFirstShard()
        tokenizers: list[_SyntheticTokenizer] = []
        with tempfile.TemporaryDirectory(prefix="r09-a-contention-") as temp_root:
            model_dir, output_dir, rows = self._fixture(temp_root)
            patches = self._run_patches("cuda:0", tokenizers)
            with patches[0], patches[1], patches[2]:
                with self.assertRaises(contracts.ComputeContentionError) as caught:
                    track_a.extract_reference_trajectory_cache(
                        model_dir,
                        rows,
                        output_dir,
                        evaluator_name="smollm2-1.7b",
                        device="cuda:0",
                        max_length=16,
                        contention_monitor=monitor,
                        project_root=temp_root,
                        shard_size=2,
                        clock_fn=_TickClock(0.1),
                    )
            error = caught.exception
            self.assertEqual(len(tokenizers[0].processed), 2)
            self.assertEqual(monitor.calls, [True, False])
            self.assertEqual(error.status["code"], "CONTENT_STOPPED_SHARD_SAVED")
            self.assertEqual(len(error.completed_shards), 1)
            shard = error.completed_shards[0]
            arrays = contracts.load_validated_npz(
                shard["cache_path"],
                "r09_track_a_cache_npz",
                project_root=temp_root,
                allow_pickle=False,
                expected_sha256=shard["cache_sha256"],
            )
            self.assertEqual(arrays["document_offsets_int64"].tolist(), [0, 2, 4])

    def test_retry_resumes_same_directory_and_matches_uninterrupted_cache(self) -> None:
        class StopAtFirstShard:
            gpu_id = 4

            def __init__(self) -> None:
                self.calls = 0

            def check(self, force: bool = False) -> None:
                self.calls += 1
                if self.calls == 2:
                    raise contracts.ComputeContentionError({"gpu_id": 4, "safe": False, "reason": "synthetic stop"})

        class ClearMonitor:
            gpu_id = 4

            def check(self, force: bool = False) -> None:
                return None

        tokenizers: list[_SyntheticTokenizer] = []
        with tempfile.TemporaryDirectory(prefix="r09-a-shard-resume-") as temp_root:
            model_dir, output_dir, rows = self._fixture(temp_root)
            first_patches = self._run_patches("cuda:0", tokenizers)
            with first_patches[0], first_patches[1], first_patches[2]:
                with self.assertRaises(contracts.ComputeContentionError) as caught:
                    track_a.extract_reference_trajectory_cache(
                        model_dir,
                        rows,
                        output_dir,
                        evaluator_name="smollm2-1.7b",
                        device="cuda:0",
                        max_length=16,
                        contention_monitor=StopAtFirstShard(),
                        project_root=temp_root,
                        shard_size=2,
                        clock_fn=_TickClock(0.1),
                    )
            saved_prefix = caught.exception.completed_shards
            self.assertEqual(len(saved_prefix), 1)
            self.assertEqual((saved_prefix[0]["start_row"], saved_prefix[0]["end_row"]), (0, 2))
            original_shard_sha = saved_prefix[0]["cache_sha256"]
            original_manifest_sha = saved_prefix[0]["manifest_sha256"]
            original_manifest = contracts.load_validated_json(
                saved_prefix[0]["manifest_path"],
                "r09_manifest_json",
                project_root=temp_root,
                expected_sha256=original_manifest_sha,
            )
            self.assertEqual(original_manifest["device"], "cuda:4")
            self.assertEqual(original_manifest["backend"], "cuda")
            self.assertEqual(original_manifest["extraction_signature"]["model_dtype"], "torch.float32")

            retry_patches = self._run_patches("cuda:0", tokenizers)
            with retry_patches[0], retry_patches[1], retry_patches[2]:
                resumed = track_a.extract_reference_trajectory_cache(
                    model_dir,
                    rows,
                    output_dir,
                    evaluator_name="smollm2-1.7b",
                    device="cuda:0",
                    max_length=16,
                    contention_monitor=ClearMonitor(),
                    project_root=temp_root,
                    shard_size=2,
                    clock_fn=_TickClock(0.1),
                )
            self.assertEqual(tokenizers[1].processed, ["text2", "text3", "text4"])
            self.assertEqual(len(resumed["completed_shards"]), 3)
            self.assertEqual(resumed["completed_shards"][0]["cache_sha256"], original_shard_sha)
            self.assertEqual(resumed["completed_shards"][0]["manifest_sha256"], original_manifest_sha)
            final_manifest = contracts.load_validated_json(
                resumed["manifest_path"],
                "r09_manifest_json",
                project_root=temp_root,
                expected_sha256=resumed["manifest_sha256"],
            )
            self.assertEqual(final_manifest["device"], "cuda:4")
            self.assertEqual(final_manifest["backend"], "cuda")
            self.assertEqual(final_manifest["extraction_signature"], original_manifest["extraction_signature"])

            uninterrupted_dir = pathlib.Path(temp_root) / "runs" / "NTL-R09" / "uninterrupted"
            uninterrupted_dir.mkdir(parents=True)
            baseline_patches = self._run_patches("cuda:4", tokenizers)
            with baseline_patches[0], baseline_patches[1], baseline_patches[2]:
                uninterrupted = track_a.extract_reference_trajectory_cache(
                    model_dir,
                    rows,
                    uninterrupted_dir,
                    evaluator_name="smollm2-1.7b",
                    device="cuda:4",
                    contention_monitor=ClearMonitor(),
                    max_length=16,
                    project_root=temp_root,
                    shard_size=2,
                    clock_fn=_TickClock(0.1),
                )
            resumed_arrays = contracts.load_validated_npz(
                resumed["cache_path"],
                "r09_track_a_cache_npz",
                project_root=temp_root,
                allow_pickle=False,
                expected_sha256=resumed["cache_sha256"],
            )
            uninterrupted_arrays = contracts.load_validated_npz(
                uninterrupted["cache_path"],
                "r09_track_a_cache_npz",
                project_root=temp_root,
                allow_pickle=False,
                expected_sha256=uninterrupted["cache_sha256"],
            )
            self.assertEqual(set(resumed_arrays), set(uninterrupted_arrays))
            for name in resumed_arrays:
                self.assertEqual(resumed_arrays[name].dtype, uninterrupted_arrays[name].dtype, name)
                self.assertEqual(resumed_arrays[name].shape, uninterrupted_arrays[name].shape, name)
                self.assertEqual(resumed_arrays[name].tobytes(), uninterrupted_arrays[name].tobytes(), name)

    def test_cross_backend_retry_rejects_before_publishing_final_cache(self) -> None:
        class StopAtFirstShard:
            gpu_id = 4

            def __init__(self) -> None:
                self.calls = 0

            def check(self, force: bool = False) -> None:
                self.calls += 1
                if self.calls == 2:
                    raise contracts.ComputeContentionError({"gpu_id": 4, "safe": False, "reason": "synthetic stop"})

        tokenizers: list[_SyntheticTokenizer] = []
        with tempfile.TemporaryDirectory(prefix="r09-a-cross-backend-") as temp_root:
            model_dir, output_dir, rows = self._fixture(temp_root)
            first_patches = self._run_patches("cuda:4", tokenizers)
            with first_patches[0], first_patches[1], first_patches[2]:
                with self.assertRaises(contracts.ComputeContentionError) as caught:
                    track_a.extract_reference_trajectory_cache(
                        model_dir,
                        rows,
                        output_dir,
                        evaluator_name="smollm2-1.7b",
                        device="cuda:4",
                        max_length=16,
                        contention_monitor=StopAtFirstShard(),
                        project_root=temp_root,
                        shard_size=2,
                        clock_fn=_TickClock(0.1),
                    )
            self.assertEqual(len(caught.exception.completed_shards), 1)

            retry_patches = self._run_patches("cpu", tokenizers)
            with retry_patches[0], retry_patches[1], retry_patches[2]:
                with self.assertRaisesRegex(
                    ValueError,
                    r"^cross-backend or extraction-setting mismatch on shard resume:",
                ):
                    track_a.extract_reference_trajectory_cache(
                        model_dir,
                        rows,
                        output_dir,
                        evaluator_name="smollm2-1.7b",
                        device="cpu",
                        max_length=16,
                        project_root=temp_root,
                        shard_size=2,
                        clock_fn=_TickClock(0.1),
                    )
            self.assertEqual(tokenizers[1].processed, [])
            self.assertFalse((output_dir / "smollm2-1.7b_trajectory_cache.npz").exists())
            self.assertFalse((output_dir / "smollm2-1.7b_trajectory_manifest.json").exists())

    def test_model_dtype_mismatch_rejects_shard_resume(self) -> None:
        tokenizers: list[_SyntheticTokenizer] = []
        with tempfile.TemporaryDirectory(prefix="r09-a-dtype-mismatch-") as temp_root:
            model_dir, output_dir, rows = self._fixture(temp_root)
            first_patches = self._run_patches("cpu", tokenizers, model_dtype="torch.float32")
            with first_patches[0], first_patches[1], first_patches[2]:
                with self.assertRaises(TimeoutError) as caught:
                    track_a.extract_reference_trajectory_cache(
                        model_dir,
                        rows,
                        output_dir,
                        evaluator_name="smollm2-1.7b",
                        device="cpu",
                        max_length=16,
                        project_root=temp_root,
                        time_cap_seconds=0.5,
                        shard_size=2,
                        clock_fn=_TickClock(0.1),
                    )
            self.assertEqual(len(caught.exception.completed_shards), 1)

            retry_patches = self._run_patches("cpu", tokenizers, model_dtype="torch.bfloat16")
            with retry_patches[0], retry_patches[1], retry_patches[2]:
                with self.assertRaisesRegex(
                    ValueError,
                    r"^cross-backend or extraction-setting mismatch on shard resume:",
                ):
                    track_a.extract_reference_trajectory_cache(
                        model_dir,
                        rows,
                        output_dir,
                        evaluator_name="smollm2-1.7b",
                        device="cpu",
                        max_length=16,
                        project_root=temp_root,
                        shard_size=2,
                        clock_fn=_TickClock(0.1),
                    )
            self.assertEqual(tokenizers[1].processed, [])
            self.assertFalse((output_dir / "smollm2-1.7b_trajectory_cache.npz").exists())
            self.assertFalse((output_dir / "smollm2-1.7b_trajectory_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
