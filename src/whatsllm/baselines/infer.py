"""Strict single-row, non-executable cold-start inference contract for R04 models."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import softmax

from ..metrics import validate_probability_matrix
from ..schema import CANONICAL_LABELS, DataContractError
from ..split import PROJECT_ROOT
from ..stress import validate_inference_input
from .artifacts import (
    load_ngram_artifact,
    load_sparse_artifact,
    load_uniform_artifact,
    verify_m3_fold_manifest,
)

os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

RUN_ROOT = PROJECT_ROOT / "runs/NTL-R04"
_UNIFORM_NAMES = {"B00_uniform"}
_SPARSE_NAMES = {
    "B01_char_tfidf_lr",
    "B02_word_style_lr",
    "B02_ablation_no_raw_length",
    "B03_combined_sparse_xrtok_lr",
    "B03_ablation_no_xrtok",
}
_M5_NAMES = {"M5b_byte_ngram5_interp", "M5b_char_ngram4_add_alpha"}
_M3_NAME = "M3_modernbert_base"


def _validate_input(input_df: pd.DataFrame) -> None:
    validate_inference_input(input_df)
    if list(input_df.columns) != ["id", "text"]:
        raise DataContractError("inference input columns must be exactly ['id', 'text']")
    if input_df["id"].isna().any() or input_df["text"].isna().any():
        raise DataContractError("inference IDs and text must be non-null")
    if input_df["id"].duplicated().any():
        raise DataContractError("inference IDs must be unique")
    if input_df["id"].map(lambda value: not isinstance(value, str) or not value.strip()).any():
        raise DataContractError("inference IDs must be non-empty strings")
    if input_df["text"].map(lambda value: not isinstance(value, str) or not value.strip()).any():
        raise DataContractError("inference text must be non-empty strings")


def _artifact_location(path: str | Path) -> tuple[str, Path, int]:
    artifact_path = Path(path).expanduser().resolve()
    try:
        relative = artifact_path.relative_to(RUN_ROOT.resolve())
    except ValueError as exc:
        raise ValueError("R04 inference artifacts must be located under runs/NTL-R04") from exc
    parts = relative.parts
    if not parts:
        raise ValueError("an experiment artifact directory is required")
    name = parts[0]
    if name in _UNIFORM_NAMES | _SPARSE_NAMES | _M5_NAMES | {_M3_NAME}:
        if len(parts) > 1 and parts[1].startswith("fold_"):
            fold = int(parts[1].split("_", 1)[1])
            return name, artifact_path, fold
        return name, artifact_path / "fold_0", 0
    raise ValueError(f"unsupported R04 model artifact: {name}")


def _uniform_predict(artifact: dict[str, Any], _text: str) -> np.ndarray:
    return np.asarray(artifact["probabilities"], dtype=np.float64)


def _sparse_predict(artifact: dict[str, Any], text: str) -> np.ndarray:
    matrix = artifact["pipeline"].transform([text])
    scores = np.asarray(matrix @ artifact["coef"].T, dtype=np.float64).reshape(-1) + artifact["intercept"]
    raw = softmax(scores)
    result = np.zeros(len(CANONICAL_LABELS), dtype=np.float64)
    for index, label in enumerate(artifact["classes"]):
        result[CANONICAL_LABELS.index(str(label))] = raw[index]
    return result


def _m5_predict(artifact: dict[str, Any], text: str) -> np.ndarray:
    raw = artifact["model"].raw_log_likelihoods([text])
    return softmax(raw[0] / float(artifact["temperature"]))


def _load_m3_artifact(artifact_dir: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .m3_encoder import verify_base_model_manifest

    verify_m3_fold_manifest(artifact_dir, _M3_NAME)
    base_dir = RUN_ROOT / "base_models/modernbert-base"
    verify_base_model_manifest(base_dir)
    tokenizer = AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(base_dir), num_labels=18, local_files_only=True, ignore_mismatched_sizes=True
    )
    checkpoint = torch.load(artifact_dir / "checkpoint.pt", map_location="cpu", weights_only=True)
    if checkpoint.get("label_order") != list(CANONICAL_LABELS):
        raise ValueError("M3 checkpoint label order differs from CANONICAL_LABELS")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return tokenizer, model, checkpoint


def _m3_predict_one(loaded: Any, text: str) -> np.ndarray:
    import torch
    tokenizer, model, checkpoint = loaded
    encoded = tokenizer(text, truncation=True, max_length=int(checkpoint.get("max_length", 384)), return_tensors="pt")
    with torch.inference_mode():
        logits = model(**encoded).logits.detach().cpu().numpy()[0]
    return softmax(logits)


def predict_single_model(model_artifact_dir: str | Path, input_df: pd.DataFrame) -> pd.DataFrame:
    """Predict independently for each row using authenticated, non-executable artifacts."""
    _validate_input(input_df)
    model_name, artifact_dir, _ = _artifact_location(model_artifact_dir)
    if not artifact_dir.exists():
        raise FileNotFoundError(f"missing fold artifact directory: {artifact_dir}")
    output_probs: list[np.ndarray] = []
    if model_name in _UNIFORM_NAMES:
        artifact = load_uniform_artifact(artifact_dir, model_name)
        for text in input_df["text"].tolist():
            output_probs.append(_uniform_predict(artifact, text))
    elif model_name in _SPARSE_NAMES:
        artifact = load_sparse_artifact(artifact_dir, model_name)
        for text in input_df["text"].tolist():
            output_probs.append(_sparse_predict(artifact, text))
    elif model_name in _M5_NAMES:
        artifact = load_ngram_artifact(artifact_dir, model_name)
        for text in input_df["text"].tolist():
            output_probs.append(_m5_predict(artifact, text))
    else:
        loaded_m3 = _load_m3_artifact(artifact_dir)
        for text in input_df["text"].tolist():
            output_probs.append(_m3_predict_one(loaded_m3, text))
    matrix = np.asarray(output_probs, dtype=np.float64).reshape(len(input_df), 18)
    ids = input_df["id"].astype(str).tolist()
    validate_probability_matrix(matrix, ids, ids, CANONICAL_LABELS)
    result = pd.DataFrame(matrix, columns=[f"prob_{label}" for label in CANONICAL_LABELS])
    result.insert(0, "model", np.asarray(CANONICAL_LABELS, dtype=object)[matrix.argmax(axis=1)])
    result.insert(0, "id", ids)
    return result
