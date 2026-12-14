"""Shared R05A protocol, OOF, and diagnostics utilities."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import f1_score, log_loss

from ...baselines.common import (
    authenticate_dev_frame, fold_id_digests, load_authenticated_dev_with_folds,
)
from ...metrics import evaluate_predictions, validate_oof_contract
from ...schema import CANONICAL_LABELS, LABEL_TO_FAMILY
from ...split import PROJECT_ROOT

RUNS_R05A = PROJECT_ROOT / "runs/NTL-R05A"
ARTIFACTS_R05A = PROJECT_ROOT / "research/NTL-R05A/artifacts"
PROTOCOL_PATH = PROJECT_ROOT / "research/NTL-R05A/protocol_config.json"


def protocol_config() -> tuple[dict[str, Any], str]:
    payload = PROTOCOL_PATH.read_bytes()
    config = json.loads(payload.decode("utf-8"))
    if not isinstance(config, dict):
        raise ValueError("R05A protocol must be a JSON object")
    return config, hashlib.sha256(payload).hexdigest()


def calibration_diagnostics(truth_labels: Any, probs: Any) -> dict[str, float]:
    y = np.asarray(truth_labels, dtype=object)
    p = np.asarray(probs, dtype=np.float64)
    if p.shape != (len(y), 18) or len(y) == 0 or not np.isfinite(p).all():
        raise ValueError("probs must be a finite non-empty n x 18 matrix")
    if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-7):
        raise ValueError("probs rows must be normalized")
    try:
        yi = np.asarray([CANONICAL_LABELS.index(str(label)) for label in y], dtype=int)
    except ValueError as exc:
        raise ValueError("unmapped truth label") from exc
    one_hot = np.eye(18)[yi]
    confidence = p.max(axis=1)
    correct = p.argmax(axis=1) == yi
    bins = np.minimum((confidence * 15).astype(int), 14)
    ece = sum((bins == b).mean() * abs(correct[bins == b].mean() - confidence[bins == b].mean())
              for b in range(15) if np.any(bins == b))
    return {"brier_score": float(np.mean(np.sum((p - one_hot) ** 2, axis=1))), "ece_15_bins": float(ece)}


def build_and_save_r05a_oof(dev_df: pd.DataFrame, probs: Any, logits: Any,
                            provenance_meta: dict[str, Any], *, exp_id: str,
                            extra_oof_columns: dict[str, Any] | None = None,
                            save: bool = True) -> tuple[pd.DataFrame, dict[str, Any]]:
    dev_df = authenticate_dev_frame(dev_df) if save else dev_df.copy()
    p, z = np.asarray(probs, dtype=float), np.asarray(logits, dtype=float)
    if p.shape != (2159, 18) or z.shape != p.shape or not np.isfinite(p).all() or not np.isfinite(z).all():
        raise ValueError("R05A OOF matrices must be finite 2159 x 18 arrays")
    if np.any(p < 0) or not np.allclose(p.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("OOF probabilities must be normalized")
    oof = dev_df[["id", "prompt_id", "dev_fold", "model"]].copy()
    oof["pred_model"] = np.asarray(CANONICAL_LABELS, dtype=object)[p.argmax(axis=1)]
    for j, label in enumerate(CANONICAL_LABELS):
        oof[f"prob_{label}"] = p[:, j]
        oof[f"logit_{label}"] = z[:, j]
    for key, values in (extra_oof_columns or {}).items():
        oof[key] = np.asarray(values)
    contract = validate_oof_contract(oof, str(PROJECT_ROOT / "research/NTL-R03/artifacts/split_assignments.csv"),
        provenance_meta, _train_csv=PROJECT_ROOT / "reproduction/data/official/train.csv",
        split_manifest_path=PROJECT_ROOT / "research/NTL-R03/artifacts/split_manifest.json",
        access_log_path=RUNS_R05A / "dev_only_access_log.jsonl")
    probs_df = pd.DataFrame(p, columns=list(CANONICAL_LABELS)); probs_df.insert(0, "id", oof.id.astype(str))
    truth = dev_df[["id", "prompt_id", "dev_fold", "model"]]
    pred = oof[["id", "pred_model"]].rename(columns={"pred_model": "model"})
    metrics = evaluate_predictions(truth, pred, probs_df)
    metrics.update(calibration_diagnostics(dev_df.model.tolist(), p))
    metrics["fold_balanced_accuracy"] = {}
    for fold in range(5):
        mask = dev_df.dev_fold.to_numpy() == fold
        metrics["fold_balanced_accuracy"][str(fold)] = evaluate_predictions(
            truth.loc[mask].reset_index(drop=True), pred.loc[mask].reset_index(drop=True),
            probs_df.loc[mask].reset_index(drop=True))["balanced_accuracy_18"]
    lengths = dev_df.text.map(lambda x: len(str(x).split())).to_numpy()
    metrics["length_bucket_balanced_accuracy"] = {}
    for name, mask in {"<=70": lengths <= 70, "71-130": (lengths > 70) & (lengths <= 130), ">130": lengths > 130}.items():
        metrics["length_bucket_balanced_accuracy"][name] = evaluate_predictions(
            truth.loc[mask].reset_index(drop=True), pred.loc[mask].reset_index(drop=True),
            probs_df.loc[mask].reset_index(drop=True), allow_incomplete_classes=True) if mask.any() else None
    metrics.update({"oof_contract": contract, "protocol_sha256": protocol_config()[1], "model_name": exp_id,
                    "provenance": provenance_meta})
    if save:
        run_dir = RUNS_R05A / exp_id; run_dir.mkdir(parents=True, exist_ok=True)
        ARTIFACTS_R05A.mkdir(parents=True, exist_ok=True)
        oof.to_parquet(run_dir / "oof.parquet", index=False)
        manifest = {"protocol_version": protocol_config()[0]["protocol_version"], "protocol_sha256": protocol_config()[1],
                    "model_name": exp_id, "n_rows": len(oof), "label_order": list(CANONICAL_LABELS), "oof_file": "oof.parquet",
                    "provenance": provenance_meta, "metrics_file": f"{exp_id}_metrics.json"}
        (run_dir / "experiment_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)+"\n")
        (ARTIFACTS_R05A / f"{exp_id}_metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True, allow_nan=False)+"\n")
    return oof, metrics
