"""Non-executable, SHA-256-authenticated artifact serialization for NTL-R04 models."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from ..schema import CANONICAL_LABELS
from .features import DEFAULT_TOKENIZER_SPECS, FoldSparseFeaturePipeline, TokenizerSpec
from .m5b_ngram_lm import SourceConditionedNgramLM

MANIFEST_NAME = "artifact_manifest.json"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(fold_dir: Path, kind: str, experiment_id: str, filenames: list[str], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    files = {}
    for name in filenames:
        path = fold_dir / name
        files[name] = {"sha256": file_sha256(path), "size_bytes": int(path.stat().st_size)}
    manifest: dict[str, Any] = {
        "format_version": "r04_safe_artifact_v1",
        "kind": kind,
        "experiment_id": experiment_id,
        "label_order": list(CANONICAL_LABELS),
        "files": files,
    }
    if extra:
        manifest.update(extra)
    (fold_dir / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_artifact_manifest(
    fold_dir: Path,
    expected_experiment_id: str,
    expected_kind: str,
    *,
    required_files: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    manifest_path = fold_dir / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"missing authenticated artifact manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != "r04_safe_artifact_v1":
        raise ValueError("unsupported artifact manifest format")
    if manifest.get("kind") != expected_kind:
        raise ValueError(f"artifact kind mismatch: expected {expected_kind}, got {manifest.get('kind')}")
    if manifest.get("experiment_id") != expected_experiment_id:
        raise ValueError("artifact experiment_id does not match directory")
    if manifest.get("label_order") != list(CANONICAL_LABELS):
        raise ValueError("artifact label_order differs from CANONICAL_LABELS")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("artifact manifest has no registered files")
    if required_files is not None:
        missing = sorted(set(required_files).difference(files.keys()))
        if missing:
            raise ValueError(f"artifact manifest missing required file checksum entries: {missing}")
    for name, meta in files.items():
        if "/" in name or "\\" in name or name in {".", ".."}:
            raise ValueError(f"invalid artifact filename in manifest: {name}")
        target = fold_dir / name
        if not target.is_file():
            raise FileNotFoundError(f"missing artifact file: {target}")
        if int(target.stat().st_size) != int(meta["size_bytes"]) or file_sha256(target) != str(meta["sha256"]):
            raise ValueError(f"artifact SHA-256 verification failed for {name}")
    return manifest


def save_uniform_artifact(fold_dir: Path, experiment_id: str = "B00_uniform") -> dict[str, Any]:
    fold_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "kind": "uniform",
        "experiment_id": experiment_id,
        "label_order": list(CANONICAL_LABELS),
        "probabilities": [1.0 / len(CANONICAL_LABELS)] * len(CANONICAL_LABELS),
    }
    (fold_dir / "model_state.json").write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _write_manifest(fold_dir, "uniform", experiment_id, ["model_state.json"])


def load_uniform_artifact(fold_dir: Path, expected_experiment_id: str = "B00_uniform") -> dict[str, Any]:
    verify_artifact_manifest(fold_dir, expected_experiment_id, "uniform", required_files=("model_state.json",))
    return json.loads((fold_dir / "model_state.json").read_text(encoding="utf-8"))


def _vectorizer_state(vec: Any) -> tuple[dict[str, Any], np.ndarray]:
    params = {
        "analyzer": vec.analyzer,
        "ngram_range": list(vec.ngram_range),
        "max_features": vec.max_features,
        "min_df": vec.min_df,
        "lowercase": vec.lowercase,
        "sublinear_tf": vec.sublinear_tf,
        "token_pattern": vec.token_pattern,
        "vocabulary": {str(k): int(v) for k, v in vec.vocabulary_.items()},
    }
    return params, np.asarray(vec.idf_, dtype=np.float64)


def _restore_vectorizer(vec: Any, state: dict[str, Any], idf: np.ndarray) -> None:
    from sklearn.feature_extraction.text import TfidfTransformer

    vocab = {str(k): int(v) for k, v in state["vocabulary"].items()}
    vec.vocabulary_ = vocab
    vec.fixed_vocabulary_ = True
    transformer = TfidfTransformer(
        norm=vec.norm,
        use_idf=vec.use_idf,
        smooth_idf=vec.smooth_idf,
        sublinear_tf=vec.sublinear_tf,
    )
    transformer.idf_ = np.asarray(idf, dtype=np.float64)
    n_features = len(idf)
    transformer._idf_diag = sparse.spdiags(transformer.idf_, diags=0, m=n_features, n=n_features, format="csr")
    transformer.n_features_in_ = n_features
    vec._tfidf = transformer


def save_sparse_artifact(fold_dir: Path, experiment_id: str, pipeline: FoldSparseFeaturePipeline, classifier: Any) -> dict[str, Any]:
    fold_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "coef": np.asarray(classifier.coef_, dtype=np.float64),
        "intercept": np.asarray(classifier.intercept_, dtype=np.float64),
    }
    state: dict[str, Any] = {
        "kind": "sparse_lr",
        "experiment_id": experiment_id,
        "label_order": list(CANONICAL_LABELS),
        "classes": [str(label) for label in classifier.classes_],
        "include_char": bool(pipeline.include_char),
        "include_word": bool(pipeline.include_word),
        "include_raw_length": bool(pipeline.include_raw_length),
        "include_normalized_style": bool(pipeline.include_normalized_style),
        "include_cross_tokenizer": bool(pipeline.include_cross_tokenizer),
        "style_fitted": bool(pipeline._style_fitted),
        "tokenizer_specs": [
            {"name": s.name, "path": s.path, "sha256": s.sha256}
            if isinstance(s, TokenizerSpec)
            else {"name": str(s["name"]), "path": str(s["path"]), "sha256": str(s["sha256"])}
            for s in (pipeline.tokenizer_specs or DEFAULT_TOKENIZER_SPECS)
        ],
    }
    if pipeline.char_vectorizer is not None:
        char_state, char_idf = _vectorizer_state(pipeline.char_vectorizer)
        state["char_vectorizer"] = char_state
        arrays["char_idf"] = char_idf
    if pipeline.word_vectorizer is not None:
        word_state, word_idf = _vectorizer_state(pipeline.word_vectorizer)
        state["word_vectorizer"] = word_state
        arrays["word_idf"] = word_idf
    if pipeline._style_fitted:
        arrays["scaler_scale"] = np.asarray(pipeline.scaler.scale_, dtype=np.float64)
        arrays["scaler_mean"] = np.asarray(pipeline.scaler.mean_, dtype=np.float64)
        arrays["scaler_var"] = np.asarray(pipeline.scaler.var_, dtype=np.float64)
        state["scaler_n_features_in"] = int(pipeline.scaler.n_features_in_)
        state["scaler_n_samples_seen"] = int(pipeline.scaler.n_samples_seen_)
    (fold_dir / "model_state.json").write_text(json.dumps(state, separators=(",", ":"), sort_keys=True), encoding="utf-8")
    np.savez_compressed(fold_dir / "model_arrays.npz", **arrays)
    return _write_manifest(fold_dir, "sparse_lr", experiment_id, ["model_state.json", "model_arrays.npz"])


def load_sparse_artifact(fold_dir: Path, expected_experiment_id: str) -> dict[str, Any]:
    verify_artifact_manifest(
        fold_dir,
        expected_experiment_id,
        "sparse_lr",
        required_files=("model_state.json", "model_arrays.npz"),
    )
    state = json.loads((fold_dir / "model_state.json").read_text(encoding="utf-8"))
    with np.load(fold_dir / "model_arrays.npz", allow_pickle=False) as loaded:
        arrays = {key: loaded[key] for key in loaded.files}
    char_cfg = state.get("char_vectorizer") or {}
    word_cfg = state.get("word_vectorizer") or {}
    specs = tuple(TokenizerSpec(s["name"], s["path"], s["sha256"]) for s in state["tokenizer_specs"])
    pipeline = FoldSparseFeaturePipeline(
        include_char=bool(state["include_char"]),
        include_word=bool(state["include_word"]),
        include_raw_length=bool(state["include_raw_length"]),
        include_normalized_style=bool(state["include_normalized_style"]),
        include_cross_tokenizer=bool(state["include_cross_tokenizer"]),
        char_ngram_range=tuple(char_cfg.get("ngram_range", (2, 5))),
        char_max_features=int(char_cfg.get("max_features", 80000)),
        char_min_df=int(char_cfg.get("min_df", 2)),
        word_ngram_range=tuple(word_cfg.get("ngram_range", (1, 2))),
        word_max_features=int(word_cfg.get("max_features", 40000)),
        word_min_df=int(word_cfg.get("min_df", 2)),
        tokenizer_specs=specs,
    )
    if pipeline.char_vectorizer is not None:
        _restore_vectorizer(pipeline.char_vectorizer, char_cfg, arrays["char_idf"])
    if pipeline.word_vectorizer is not None:
        _restore_vectorizer(pipeline.word_vectorizer, word_cfg, arrays["word_idf"])
    if state.get("style_fitted"):
        pipeline.scaler.scale_ = arrays["scaler_scale"]
        pipeline.scaler.mean_ = arrays["scaler_mean"]
        pipeline.scaler.var_ = arrays["scaler_var"]
        pipeline.scaler.n_features_in_ = int(state["scaler_n_features_in"])
        pipeline.scaler.n_samples_seen_ = int(state["scaler_n_samples_seen"])
        pipeline._style_fitted = True
    return {
        "kind": "sparse_lr",
        "experiment_id": state["experiment_id"],
        "label_order": state["label_order"],
        "classes": state["classes"],
        "pipeline": pipeline,
        "coef": arrays["coef"],
        "intercept": arrays["intercept"],
    }


def _pack_counter(counter: dict[tuple[int, ...], int]) -> dict[str, int]:
    return {",".join(str(x) for x in key): int(value) for key, value in counter.items()}


def _unpack_counter(raw: dict[str, int]) -> Counter[tuple[int, ...]]:
    return Counter({
        (() if key == "" else tuple(int(part) for part in key.split(","))): int(value)
        for key, value in raw.items()
    })


def save_ngram_artifact(fold_dir: Path, experiment_id: str, model: SourceConditionedNgramLM, temperature: float) -> dict[str, Any]:
    fold_dir.mkdir(parents=True, exist_ok=True)
    state = {
        "kind": "ngram_lm",
        "experiment_id": experiment_id,
        "label_order": list(CANONICAL_LABELS),
        "temperature": float(temperature),
        "unit": model.unit,
        "order": int(model.order),
        "alpha": float(model.alpha),
        "interp_weights": [float(w) for w in model.interp_weights],
        "vocab_size": int(model.vocab_size_),
        "eos_id": int(model.eos_id_),
        "unk_id": int(model.unk_id_) if hasattr(model, "unk_id_") else None,
        "vocabulary": list(model.vocabulary_) if model.vocabulary_ is not None else None,
        "char_to_id": {str(k): int(v) for k, v in model.char_to_id_.items()} if model.char_to_id_ is not None else None,
        "class_counts": {
            str(label): [_pack_counter(dict(counter)) for counter in counters]
            for label, counters in model.class_counts_.items()
        },
        "context_counts": {
            str(label): [_pack_counter(dict(counter)) for counter in counters]
            for label, counters in model.context_counts_.items()
        },
    }
    payload = json.dumps(state, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with gzip.open(fold_dir / "model_state.json.gz", "wb", compresslevel=5) as handle:
        handle.write(payload)
    return _write_manifest(fold_dir, "ngram_lm", experiment_id, ["model_state.json.gz"])


def load_ngram_artifact(fold_dir: Path, expected_experiment_id: str) -> dict[str, Any]:
    verify_artifact_manifest(
        fold_dir,
        expected_experiment_id,
        "ngram_lm",
        required_files=("model_state.json.gz",),
    )
    with gzip.open(fold_dir / "model_state.json.gz", "rb") as handle:
        state = json.loads(handle.read().decode("utf-8"))
    model = SourceConditionedNgramLM(
        unit=state["unit"],
        order=int(state["order"]),
        alpha=float(state["alpha"]),
        interp_weights=state["interp_weights"],
    )
    model.vocab_size_ = int(state["vocab_size"])
    model.eos_id_ = int(state["eos_id"])
    if state.get("unk_id") is not None:
        model.unk_id_ = int(state["unk_id"])
    model.vocabulary_ = tuple(state["vocabulary"]) if state.get("vocabulary") is not None else None
    model.char_to_id_ = {str(k): int(v) for k, v in state["char_to_id"].items()} if state.get("char_to_id") is not None else None
    model.class_counts_ = {
        str(label): [_unpack_counter(raw) for raw in counters]
        for label, counters in state["class_counts"].items()
    }
    model.context_counts_ = {
        str(label): [_unpack_counter(raw) for raw in counters]
        for label, counters in state["context_counts"].items()
    }
    model.is_fitted_ = True
    return {
        "kind": "ngram_lm",
        "experiment_id": state["experiment_id"],
        "label_order": state["label_order"],
        "temperature": float(state["temperature"]),
        "model": model,
    }


def write_m3_fold_manifest(
    fold_dir: Path,
    *,
    protocol_sha256: str,
    base_model_revision: str,
    base_model_safetensors_sha256: str,
    train_ids_sha256: str,
    val_ids_sha256: str,
    experiment_id: str = "M3_modernbert_base",
) -> dict[str, Any]:
    files = ["checkpoint.pt"]
    if (fold_dir / "predictions.npz").is_file():
        files.append("predictions.npz")
    return _write_manifest(
        fold_dir,
        "m3_encoder",
        experiment_id,
        files,
        extra={
            "protocol_sha256": protocol_sha256,
            "base_model_revision": base_model_revision,
            "base_model_safetensors_sha256": base_model_safetensors_sha256,
            "train_ids_sha256": train_ids_sha256,
            "val_ids_sha256": val_ids_sha256,
        },
    )


def verify_m3_fold_manifest(
    fold_dir: Path,
    expected_experiment_id: str = "M3_modernbert_base",
    *,
    require_predictions: bool = False,
) -> dict[str, Any]:
    required = ("checkpoint.pt", "predictions.npz") if require_predictions else ("checkpoint.pt",)
    return verify_artifact_manifest(fold_dir, expected_experiment_id, "m3_encoder", required_files=required)
