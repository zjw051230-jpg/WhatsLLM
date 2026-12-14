from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.astra_panel_eval import (
    LABELS,
    align_oof_frame,
    build_registered_predictors,
    evaluate_panel,
    load_oof_predictions,
    load_residual,
)
from whatsllm.experiments.r07.common import logpool_probs


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _fixture(seed: int = 20261207):
    rng = np.random.default_rng(seed)
    rows = []
    for prompt in range(50):
        for class_index, label in enumerate(LABELS):
            rows.append(
                {
                    "id": f"dev-{prompt:02d}-{class_index:02d}",
                    "prompt_id": f"prompt-{prompt:02d}",
                    "r06_dev_fold": prompt // 10,
                    "model": label,
                }
            )
    dev = pd.DataFrame(rows)
    y = np.tile(np.arange(len(LABELS)), 50)

    def probabilities(boost: float) -> np.ndarray:
        values = rng.lognormal(mean=-0.1, sigma=0.7, size=(len(dev), len(LABELS))).astype(np.float64)
        values[np.arange(len(dev)), y] += boost
        return values / values.sum(axis=1, keepdims=True)

    p7 = probabilities(0.50)
    pb8 = probabilities(0.56)
    oofs = {"NP": probabilities(0.70), "SR": probabilities(0.62)}
    residual = rng.uniform(-0.8, 0.8, size=(len(dev), len(LABELS))).astype(np.float64)
    return dev, p7, pb8, oofs, residual


def _oof_frame(dev: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    frame = dev[["id", "prompt_id", "r06_dev_fold", "model"]].copy()
    for index, label in enumerate(LABELS):
        frame[f"prob_{label}"] = probs[:, index]
    return frame


def _residual_frame(dev: pd.DataFrame, residual: np.ndarray) -> pd.DataFrame:
    frame = dev[["id", "prompt_id", "r06_dev_fold", "model"]].copy()
    for index, label in enumerate(LABELS):
        frame[f"residual_{label}"] = residual[:, index]
    return frame


class AstraPanelEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dev, self.p7, self.pb8, self.oofs, self.residual = _fixture()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _save_input_set(self, name: str, *, shuffled: bool):
        directory = self.root / name
        directory.mkdir()
        permutation = np.random.default_rng(121 if shuffled else 7).permutation(len(self.dev))
        paths = {}
        for label, probs in self.oofs.items():
            path = directory / f"{label}.parquet"
            _oof_frame(self.dev, probs).iloc[permutation].to_parquet(path, index=False)
            paths[label] = path
        residual_path = directory / "R_CT.parquet"
        _residual_frame(self.dev, self.residual).iloc[permutation].to_parquet(residual_path, index=False)
        paths["R_CT"] = residual_path
        return paths

    def _load_input_set(self, paths):
        oofs = {
            name: load_oof_predictions(path, self.dev, source=name)[0]
            for name, path in paths.items()
            if name in {"NP", "SR"}
        }
        residuals = {"R_CT": load_residual(paths["R_CT"], self.dev)[0]}
        return oofs, residuals

    def test_id_shuffled_oof_parquet_has_identical_metrics_transitions_and_portfolios(self) -> None:
        normal_paths = self._save_input_set("normal", shuffled=False)
        shuffled_paths = self._save_input_set("shuffled", shuffled=True)
        normal_oofs, normal_residuals = self._load_input_set(normal_paths)
        shuffled_oofs, shuffled_residuals = self._load_input_set(shuffled_paths)
        components = {"NP": "NP", "SR": "SR", "R_CT": "R_CT"}
        normal, _ = build_registered_predictors(
            self.p7,
            self.pb8,
            normal_oofs,
            normal_residuals,
            components=components,
            p_c2=probabilities_for_test(self.pb8, self.p7),
        )
        shuffled, _ = build_registered_predictors(
            self.p7,
            self.pb8,
            shuffled_oofs,
            shuffled_residuals,
            components=components,
            p_c2=probabilities_for_test(self.pb8, self.p7),
        )
        normal_panel = evaluate_panel(self.dev, normal, p7=self.p7, pb8=self.pb8, code_sha256="fixed")
        shuffled_panel = evaluate_panel(self.dev, shuffled, p7=self.p7, pb8=self.pb8, code_sha256="fixed")

        normal_rows = {row["predictor"]: row for row in normal_panel["metrics_rows"]}
        shuffled_rows = {row["predictor"]: row for row in shuffled_panel["metrics_rows"]}
        self.assertEqual(set(normal_rows), set(shuffled_rows))
        for name in normal_rows:
            for field in (
                "hits",
                "ba",
                "ll",
                "transition_vs_7g_json",
                "transition_vs_b8_json",
                "rescued_vs_7g",
                "spoiled_vs_7g",
                "rescued_vs_b8",
                "spoiled_vs_b8",
            ):
                self.assertEqual(normal_rows[name][field], shuffled_rows[name][field], (name, field))
            np.testing.assert_array_equal(normal[name], shuffled[name], err_msg=name)
        self.assertIn("Portfolio_NP_CT", normal)
        self.assertIn("Portfolio_NP_CT_SR", normal)

    def test_missing_duplicate_wrong_columns_and_manifest_mismatch_raise_value_error(self) -> None:
        valid = _oof_frame(self.dev, self.oofs["NP"])

        missing_id = valid.copy()
        missing_id.loc[missing_id.index[0], "id"] = "not-a-dev-id"
        with self.assertRaisesRegex(ValueError, "ID mismatch"):
            align_oof_frame(self.dev, missing_id, source="missing")

        with self.assertRaisesRegex(ValueError, "900 rows"):
            align_oof_frame(self.dev, valid.iloc[:-1].copy(), source="short")

        duplicate = valid.copy()
        duplicate.loc[duplicate.index[-1], "id"] = duplicate.loc[duplicate.index[0], "id"]
        with self.assertRaisesRegex(ValueError, "duplicate IDs"):
            align_oof_frame(self.dev, duplicate, source="duplicate")

        wrong_columns = valid.rename(columns={f"prob_{LABELS[0]}": "prob_class_00"})
        with self.assertRaisesRegex(ValueError, "canonical"):
            align_oof_frame(self.dev, wrong_columns, source="wrong-classes")

        wrong_fold = valid.copy()
        wrong_fold.loc[0, "r06_dev_fold"] = 4
        with self.assertRaisesRegex(ValueError, "fold mismatch"):
            align_oof_frame(self.dev, wrong_fold, source="wrong-fold")

        bad_dir = self.root / "bad_manifest"
        bad_dir.mkdir()
        bad_path = bad_dir / "oof.parquet"
        valid.to_parquet(bad_path, index=False)
        (bad_dir / "artifact_manifest.json").write_text(
            json.dumps({"files": [{"path": "oof.parquet", "sha256": "0" * 64}]}),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            load_oof_predictions(bad_path, self.dev, source="bad-manifest")

    def test_numeric_npz_residual_uses_allow_pickle_false_and_joins_by_id(self) -> None:
        permutation = np.random.default_rng(88).permutation(len(self.dev))
        path = self.root / "residual.npz"
        np.savez_compressed(
            path,
            id=self.dev["id"].astype(str).to_numpy(dtype="U")[permutation],
            model=self.dev["model"].astype(str).to_numpy(dtype="U")[permutation],
            r06_dev_fold=self.dev["r06_dev_fold"].to_numpy()[permutation],
            R_CT=self.residual[permutation],
            class_order=np.asarray(LABELS),
        )
        loaded, _ = load_residual(path, self.dev, source="R_CT")
        np.testing.assert_array_equal(loaded, self.residual)

    def test_class_count_and_transition_accounting_conserve_for_every_predictor(self) -> None:
        predictors, _ = build_registered_predictors(
            self.p7,
            self.pb8,
            self.oofs,
            {"R_CT": self.residual},
            components={"NP": "NP", "SR": "SR", "R_CT": "R_CT"},
            p_c2=probabilities_for_test(self.pb8, self.p7),
        )
        evaluated = evaluate_panel(self.dev, predictors, p7=self.p7, pb8=self.pb8, code_sha256="fixed")
        by_name = {row["predictor"]: row for row in evaluated["metrics_rows"]}
        self.assertEqual(len(by_name), len(predictors))
        for name, row in by_name.items():
            self.assertEqual(row["hits"] + row["within_family_errors"] + row["cross_family_errors"], 900, name)
            detail = evaluated["predictor_details"][name]
            for ref_name in ("7g", "B8"):
                transition = detail[f"transition_vs_{ref_name.lower()}"]
                self.assertEqual(sum(sum(cells) for cells in transition["counts"]), 900, (name, ref_name))
                ref_hits = by_name[ref_name]["hits"]
                self.assertEqual(
                    transition["rescued"] - transition["spoiled"],
                    row["hits"] - ref_hits,
                    (name, ref_name),
                )

    def test_exact_registered_portfolio_and_drop_one_formulas(self) -> None:
        predictors, _ = build_registered_predictors(
            self.p7,
            self.pb8,
            self.oofs,
            {"R_CT": self.residual},
            components={"NP": "NP", "SR": "SR", "R_CT": "R_CT"},
            p_c2=probabilities_for_test(self.pb8, self.p7),
        )
        np_prob, sr_prob = self.oofs["NP"], self.oofs["SR"]
        expected = {
            "Portfolio_NP_CT": _softmax((8.0 * np.log(self.pb8) + np.log(np_prob)) / 9.0 + 0.35 * self.residual),
            "Portfolio_NP_CT_SR": _softmax(
                (8.0 * np.log(self.pb8) + np.log(np_prob) + np.log(sr_prob)) / 10.0 + 0.35 * self.residual
            ),
            "Portfolio_NP_CT_SR_drop_NP": _softmax(
                (8.0 * np.log(self.pb8) + np.log(sr_prob)) / 9.0 + 0.35 * self.residual
            ),
            "Portfolio_NP_CT_SR_drop_CT": _softmax(
                (8.0 * np.log(self.pb8) + np.log(np_prob) + np.log(sr_prob)) / 10.0
            ),
            "Portfolio_NP_CT_SR_drop_SR": _softmax(
                (8.0 * np.log(self.pb8) + np.log(np_prob)) / 9.0 + 0.35 * self.residual
            ),
            "Portfolio_NP_CT_SR_drop_C2": _softmax(
                (7.0 * np.log(self.p7) + np.log(np_prob) + np.log(sr_prob)) / 9.0 + 0.35 * self.residual
            ),
        }
        for name, reference in expected.items():
            self.assertIn(name, predictors)
            error = float(np.max(np.abs(predictors[name] - reference)))
            self.assertLess(error, 1e-12, name)


def probabilities_for_test(pb8: np.ndarray, p7: np.ndarray) -> np.ndarray:
    """Return a deterministic C2 table for the drop-C2 formula fixture."""
    return logpool_probs([pb8, p7])


if __name__ == "__main__":
    unittest.main()
