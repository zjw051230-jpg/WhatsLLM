"""R08-F0 factorial runner and exact R07 reusable readout components.

This module consumes only caller-supplied frozen vectors and fit rows. It never
loads training corpora itself. The public replay path reads archived OOF tables
through the allowlisted loaders in :mod:`r08.contracts`.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import pathlib
import platform
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from whatsllm.experiments.r07.common import (
    LABELS as R07_LABELS,
    LABEL_TO_IDX as R07_LABEL_TO_IDX,
    NUM_CLASSES as R07_NUM_CLASSES,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    logpool_probs,
    normalize_probs,
)
from whatsllm.experiments.r07.prompt_deconfound import fit_prompt_nuisance_whitener
from whatsllm.experiments.r08 import contracts


BACKBONE_ORDER = tuple(contracts.BACKBONE_ORDER)
NUM_CLASSES = 18
INPUT_DIM = 1024
HIDDEN_DIM = 384
PROJECTION_DIM = 192
SUPCON_TEMPERATURE = 0.12
SUPCON_WEIGHT = 0.35
CE_WEIGHT = 0.65
READOUT_LR = 0.0015
READOUT_WEIGHT_DECAY = 0.02
READOUT_BATCH_SIZE = 144
READOUT_MIN_BATCH_SIZE = 32
F0_SEEDS = (20261207, 20261208)

CELL_SPECS: Mapping[str, tuple[str, str]] = {
    "r08_01_f0_raw_ce": ("X", "ce_only"),
    "r08_02_f0_raw_supcon": ("X", "ce_supcon_random_neg"),
    "r08_03_f0_whitened_ce": ("Z", "ce_only"),
    "r08_04_f0_whitened_supcon": ("Z", "ce_supcon_random_neg"),
}


class R08ReadoutMLP(nn.Module):
    """R07 A2 readout: two hidden blocks, an 18-way head, and SupCon head."""

    def __init__(
        self,
        in_dim: int = INPUT_DIM,
        hidden_dim: int = HIDDEN_DIM,
        proj_dim: int = PROJECTION_DIM,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Linear(hidden_dim, proj_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.backbone(x)
        projection = F.normalize(self.proj(hidden), dim=-1)
        logits = self.head(hidden)
        return logits, projection


def _parameter_count(parameters: Sequence[torch.Tensor]) -> int:
    return sum(int(parameter.numel()) for parameter in parameters)


def readout_parameter_counts(model: R08ReadoutMLP | None = None) -> dict[str, int]:
    """Return total and CE-updated parameter counts for the common readout."""
    model = model or R08ReadoutMLP()
    logit_parameters = list(model.backbone.parameters()) + list(model.head.parameters())
    return {
        "total": _parameter_count(list(model.parameters())),
        "logit_path": _parameter_count(logit_parameters),
        "supcon_head": _parameter_count(list(model.proj.parameters())),
    }


def compute_r07_supcon_loss(
    proj: torch.Tensor,
    y: torch.Tensor | np.ndarray,
    sample_weight: torch.Tensor | np.ndarray,
    temperature: float = SUPCON_TEMPERATURE,
) -> torch.Tensor:
    """R07 random-negative SupCon with valid-anchor D2 weighting."""
    if proj.ndim != 2:
        raise ValueError("proj must be a two-dimensional (batch, projection) tensor")
    if float(temperature) <= 0.0:
        raise ValueError("temperature must be positive")
    labels = torch.as_tensor(y, dtype=torch.long, device=proj.device).reshape(-1)
    weights = torch.as_tensor(sample_weight, dtype=proj.dtype, device=proj.device).reshape(-1)
    batch = int(proj.shape[0])
    if len(labels) != batch or len(weights) != batch:
        raise ValueError("proj, y, and sample_weight row counts differ")
    if batch == 0:
        raise ValueError("SupCon batch must not be empty")

    similarity = torch.matmul(proj, proj.T) / float(temperature)
    diagonal = torch.eye(batch, dtype=torch.bool, device=proj.device)
    similarity = similarity.masked_fill(diagonal, -1e9)
    positive_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~diagonal)
    negative_weight = (~diagonal).to(dtype=proj.dtype)

    similarity_max = similarity.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarity - similarity_max) * negative_weight
    denominator = torch.log(exp_similarity.sum(dim=1, keepdim=True).clamp(min=1e-12)) + similarity_max
    log_probability = similarity - denominator

    positive_counts = positive_mask.to(dtype=proj.dtype).sum(dim=1)
    valid = positive_counts > 0
    if torch.any(valid):
        supcon_per_anchor = -(
            log_probability * positive_mask.to(dtype=proj.dtype)
        ).sum(dim=1)[valid] / positive_counts[valid]
        return (supcon_per_anchor * weights[valid]).mean()
    return torch.zeros((), dtype=proj.dtype, device=proj.device)


def compute_d2_sample_weights(df_fit: pd.DataFrame) -> np.ndarray:
    """Compute exact R07 D2 weights using only the supplied fit rows."""
    if "model" in df_fit.columns:
        models = df_fit["model"].astype(str).tolist()
    elif "label" in df_fit.columns:
        models = df_fit["label"].astype(str).tolist()
    else:
        raise ValueError("df_fit requires a 'model' or 'label' column")
    if "source_group" not in df_fit.columns:
        raise ValueError("df_fit requires a 'source_group' column")
    if len(models) != len(df_fit):
        raise ValueError("fit labels do not align with fit rows")
    return compute_d2_class_weights(models, df_fit["source_group"].astype(str).tolist())


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(json.dumps(list(contiguous.shape)).encode("ascii"))
    digest.update(contiguous.tobytes(order="C"))
    return digest.hexdigest()


def _model_state_sha256(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


def _softmax_fp32(logits: np.ndarray) -> np.ndarray:
    logits_tensor = torch.as_tensor(np.asarray(logits, dtype=np.float32), dtype=torch.float32)
    return F.softmax(logits_tensor, dim=-1).cpu().numpy().astype(np.float64)


def _resolve_safe_device(
    device: str | torch.device | None,
    contention_monitor: contracts.ContentionMonitor | None,
) -> tuple[torch.device, contracts.ContentionMonitor | None]:
    """Use only CPU or verified physical GPU 4, matching the R08 device contract."""
    requested = torch.device(device) if device is not None else None
    if requested is not None and requested.type not in {"cpu", "cuda"}:
        raise ValueError("R08 readout supports CPU or authorized CUDA GPU 4 only")
    if contention_monitor is not None and int(contention_monitor.gpu_id) != 4:
        raise ValueError("R08 contention monitor must watch physical GPU 4")

    if requested is None or requested.type == "cuda":
        selection = contracts.select_authorized_device(preferred_gpu=4, fallback_cpu_threads=16)
        selected = torch.device(str(selection["device"]))
        if requested is not None and selected.type != "cuda":
            raise RuntimeError("explicit CUDA requested but physical GPU 4 failed the safety check")
        if selected.type == "cuda":
            if contention_monitor is None:
                contention_monitor = contracts.ContentionMonitor(gpu_id=4)
        return selected, contention_monitor

    cpu_threads = max(1, min(16, int(torch.get_num_threads())))
    contracts.select_authorized_device(
        preferred_gpu=4,
        fallback_cpu_threads=cpu_threads,
        allow_cuda=False,
    )
    return requested, contention_monitor


def predict_logits(model: R08ReadoutMLP, X: np.ndarray | torch.Tensor) -> np.ndarray:
    """Predict logits in eval mode using only the supplied rows."""
    parameter = next(model.parameters())
    if isinstance(X, torch.Tensor):
        values = X.to(device=parameter.device, dtype=torch.float32)
    else:
        values = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=parameter.device)
    if values.ndim == 1:
        values = values.unsqueeze(0)
    if values.ndim != 2 or values.shape[1] != model.backbone[0].in_features:
        raise ValueError("X must have shape (N, input_dim)")
    model.eval()
    with torch.inference_mode():
        if values.shape[0] == 0:
            return np.empty((0, model.head.out_features), dtype=np.float32)
        # Row-wise evaluation makes singleton and multirow calls use identical
        # floating-point kernels on every passage, including CPU BLAS backends.
        logits = torch.cat([model(values[index : index + 1])[0] for index in range(len(values))], dim=0)
    return logits.detach().cpu().numpy()


def predict_single_passage(model: R08ReadoutMLP, x_vec: np.ndarray | torch.Tensor) -> np.ndarray:
    """Predict one passage; the returned logits have shape ``(1, 18)``."""
    if isinstance(x_vec, torch.Tensor):
        values = x_vec
    else:
        values = np.asarray(x_vec)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or values.shape[0] != 1:
        raise ValueError("single-passage input must have shape (input_dim,) or (1, input_dim)")
    return predict_logits(model, values)


def train_readout_fold(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    sample_weight: np.ndarray,
    *,
    objective: str = "ce_only",
    seed: int = 20261207,
    fold: int = 0,
    head_seed: int | None = None,
    epochs: int = 45,
    device: str | torch.device | None = None,
    contention_monitor: contracts.ContentionMonitor | None = None,
) -> tuple[R08ReadoutMLP, dict[str, Any]]:
    """Train one exact R07 readout fold and return its final model and trace."""
    if objective not in {"ce_only", "ce_supcon_random_neg"}:
        raise ValueError(f"Unknown objective: {objective}")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    X = np.asarray(X_fit, dtype=np.float32)
    y = np.asarray(y_fit, dtype=np.int64).reshape(-1)
    weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    if X.ndim != 2 or X.shape[0] != len(y) or len(y) != len(weights) or len(y) == 0:
        raise ValueError("X_fit, y_fit, and sample_weight must be aligned non-empty arrays")
    if not np.isfinite(X).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("training inputs and weights must be finite with nonnegative weights")
    if np.any((y < 0) | (y >= NUM_CLASSES)):
        raise ValueError("y_fit contains a noncanonical class index")
    if not np.any(weights > 0) or float(weights.mean()) <= 0:
        raise ValueError("sample weights must have positive mean")

    effective_seed = int(seed + 10 * fold if head_seed is None else head_seed)
    torch.manual_seed(effective_seed)
    np.random.seed(effective_seed)
    rng = np.random.default_rng(effective_seed)
    chosen_device, contention_monitor = _resolve_safe_device(device, contention_monitor)
    if contention_monitor is not None:
        contention_monitor.fit_boundary()

    model = R08ReadoutMLP(in_dim=int(X.shape[1])).to(chosen_device)
    initial_state_sha256 = _model_state_sha256(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=READOUT_LR, weight_decay=READOUT_WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    x_tensor = torch.as_tensor(X, dtype=torch.float32, device=chosen_device)
    y_tensor = torch.as_tensor(y, dtype=torch.long, device=chosen_device)
    normalized_weights = weights / float(weights.mean())
    weight_tensor = torch.as_tensor(normalized_weights, dtype=torch.float32, device=chosen_device)
    permutation_digest = hashlib.sha256()
    epoch_losses: list[float] = []
    batch_counts: list[int] = []
    model.train()
    for _epoch in range(epochs):
        if contention_monitor is not None:
            contention_monitor.check_if_due(force=True)
        permutation = rng.permutation(len(y))
        permutation_digest.update(permutation.astype(np.int64, copy=False).tobytes())
        batches = [
            permutation[start : start + READOUT_BATCH_SIZE]
            for start in range(0, len(permutation), READOUT_BATCH_SIZE)
            if len(permutation[start : start + READOUT_BATCH_SIZE]) >= READOUT_MIN_BATCH_SIZE
        ]
        batch_counts.append(len(batches))
        losses: list[float] = []
        for batch_indices in batches:
            index_tensor = torch.as_tensor(batch_indices, dtype=torch.long, device=chosen_device)
            xb, yb, wb = x_tensor[index_tensor], y_tensor[index_tensor], weight_tensor[index_tensor]
            logits, projection = model(xb)
            ce_per_example = F.cross_entropy(logits, yb, reduction="none")
            loss_ce = (ce_per_example * wb).mean()
            if objective == "ce_only":
                loss = loss_ce
            else:
                loss_supcon = compute_r07_supcon_loss(
                    projection, yb, wb, temperature=SUPCON_TEMPERATURE
                )
                loss = CE_WEIGHT * loss_ce + SUPCON_WEIGHT * loss_supcon
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        scheduler.step()
        epoch_losses.append(float(np.mean(losses)) if losses else 0.0)
    model.eval()
    if contention_monitor is not None:
        contention_monitor.fit_boundary()
    trace: dict[str, Any] = {
        "seed": int(seed),
        "fold": int(fold),
        "head_seed": effective_seed,
        "permutation_seed": effective_seed,
        "initial_state_sha256": initial_state_sha256,
        "final_state_sha256": _model_state_sha256(model),
        "batch_orders_sha256": permutation_digest.hexdigest(),
        "batch_counts_per_epoch": batch_counts,
        "epoch_losses": epoch_losses,
        "objective": objective,
        "device": str(chosen_device),
        "epochs": int(epochs),
    }
    return model, trace


@dataclass
class _BackboneFitState:
    scaler: StandardScaler
    pca: PCA


@dataclass
class R07FusedRepresentationFitState:
    """In-memory sklearn fit state for a fold's R07 X/Z transform."""

    backbone_states: dict[str, _BackboneFitState]
    whitener: Any
    seed: int
    fold: int
    preprocessing_seed: int
    pca_dim_per_backbone: int

    def transform(self, raw_backbone_vecs: Mapping[str, np.ndarray], *, mode: str = "X") -> np.ndarray:
        if mode not in {"X", "Z"}:
            raise ValueError("mode must be 'X' or 'Z'")
        blocks: list[np.ndarray] = []
        row_count: int | None = None
        for backbone in BACKBONE_ORDER:
            if backbone not in raw_backbone_vecs or backbone not in self.backbone_states:
                raise ValueError(f"missing fitted backbone vector(s) for {backbone}")
            raw = np.asarray(raw_backbone_vecs[backbone], dtype=np.float64)
            if raw.ndim == 1:
                raw = raw.reshape(1, -1)
            if raw.ndim != 2:
                raise ValueError(f"{backbone} inputs must have shape (N, D)")
            if row_count is None:
                row_count = len(raw)
            elif row_count != len(raw):
                raise ValueError("backbone row counts differ")
            state = self.backbone_states[backbone]
            projected = state.pca.transform(state.scaler.transform(raw))
            projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-8)
            blocks.append(projected)
        X = np.hstack(blocks)
        return X if mode == "X" else self.whitener.transform(X)


def fit_r07_fused_representation(
    mats: Mapping[str, np.ndarray],
    fit_rows: np.ndarray,
    transform_rows: np.ndarray,
    df_fit: pd.DataFrame,
    *,
    seed: int = 20261207,
    fold: int = 0,
    pca_dim_per_backbone: int = 256,
) -> tuple[np.ndarray, np.ndarray, R07FusedRepresentationFitState]:
    """Fit R07 scaler/PCA X and legacy prompt whitener Z on fold fit rows only."""
    missing = [name for name in BACKBONE_ORDER if name not in mats]
    if missing:
        raise ValueError(f"missing frozen backbone arrays: {missing}")
    fit_index = np.asarray(fit_rows, dtype=np.int64).reshape(-1)
    transform_index = np.asarray(transform_rows, dtype=np.int64).reshape(-1)
    if len(fit_index) != len(df_fit) or len(fit_index) < 2:
        raise ValueError("df_fit must be row-aligned with at least two fit indices")
    if not len(transform_index):
        raise ValueError("at least one transform row is required")
    y_idx = np.asarray([R07_LABEL_TO_IDX[str(label)] for label in df_fit["model"]], dtype=np.int64)
    if not {"prompt_key", "source_group"}.issubset(df_fit.columns):
        raise ValueError("df_fit requires prompt_key and source_group for the legacy whitener")

    tr_blocks: list[np.ndarray] = []
    va_blocks: list[np.ndarray] = []
    backbone_states: dict[str, _BackboneFitState] = {}
    preprocessing_seed = int(seed + fold)
    for backbone in BACKBONE_ORDER:
        array = np.asarray(mats[backbone])
        if array.ndim != 2 or array.dtype.hasobject or not np.issubdtype(array.dtype, np.number):
            raise ValueError(f"{backbone} cache must be a numeric matrix")
        if max(int(fit_index.max()), int(transform_index.max())) >= len(array) or min(int(fit_index.min()), int(transform_index.min())) < 0:
            raise ValueError(f"{backbone} row index is outside its cache")
        Xtr_raw = array[fit_index].astype(np.float64)
        Xva_raw = array[transform_index].astype(np.float64)
        if not np.isfinite(Xtr_raw).all() or not np.isfinite(Xva_raw).all():
            raise ValueError(f"non-finite frozen values in {backbone}")
        scaler = StandardScaler()
        Xtr_scaled = scaler.fit_transform(Xtr_raw)
        Xva_scaled = scaler.transform(Xva_raw)
        dimension = min(int(pca_dim_per_backbone), Xtr_scaled.shape[0] - 1, Xtr_scaled.shape[1])
        if dimension < 1:
            raise ValueError(f"invalid PCA dimension for {backbone}")
        pca = PCA(n_components=dimension, svd_solver="randomized", random_state=preprocessing_seed)
        Xtr_projected = pca.fit_transform(Xtr_scaled)
        Xva_projected = pca.transform(Xva_scaled)
        Xtr_projected /= np.maximum(np.linalg.norm(Xtr_projected, axis=1, keepdims=True), 1e-8)
        Xva_projected /= np.maximum(np.linalg.norm(Xva_projected, axis=1, keepdims=True), 1e-8)
        tr_blocks.append(Xtr_projected)
        va_blocks.append(Xva_projected)
        backbone_states[backbone] = _BackboneFitState(scaler=scaler, pca=pca)

    X_fit = np.hstack(tr_blocks)
    X_transform = np.hstack(va_blocks)
    whitener = fit_prompt_nuisance_whitener(
        X_fit,
        df_fit["prompt_key"].astype(str).tolist(),
        y_idx,
        df_fit["source_group"].astype(str).tolist(),
        num_classes=NUM_CLASSES,
        lambda_prompt=6.0,
        lambda_ridge=0.08,
        l2_normalize=True,
    )
    state = R07FusedRepresentationFitState(
        backbone_states=backbone_states,
        whitener=whitener,
        seed=int(seed),
        fold=int(fold),
        preprocessing_seed=preprocessing_seed,
        pca_dim_per_backbone=int(pca_dim_per_backbone),
    )
    return X_fit, X_transform, state


def transform_single_r07_representation(
    raw_backbone_vecs: Mapping[str, np.ndarray],
    fit_state: R07FusedRepresentationFitState,
    mode: str = "X",
) -> np.ndarray:
    """Transform one raw multi-backbone passage to its R07 X or Z row."""
    result = fit_state.transform(raw_backbone_vecs, mode=mode)
    if result.shape[0] != 1:
        raise ValueError("single-passage transform expects one vector per backbone")
    return result


def _model_and_representation_arrays(
    model: R08ReadoutMLP,
    state: R07FusedRepresentationFitState,
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {
        f"model.{name}": tensor.detach().cpu().numpy()
        for name, tensor in model.state_dict().items()
    }
    for backbone in BACKBONE_ORDER:
        fitted = state.backbone_states[backbone]
        prefix = f"representation.{backbone}"
        arrays[f"{prefix}.scaler_mean"] = np.asarray(fitted.scaler.mean_)
        arrays[f"{prefix}.scaler_scale"] = np.asarray(fitted.scaler.scale_)
        arrays[f"{prefix}.scaler_var"] = np.asarray(fitted.scaler.var_)
        arrays[f"{prefix}.pca_mean"] = np.asarray(fitted.pca.mean_)
        arrays[f"{prefix}.pca_components"] = np.asarray(fitted.pca.components_)
        arrays[f"{prefix}.pca_explained_variance"] = np.asarray(fitted.pca.explained_variance_)
    arrays["whitener.mean"] = np.asarray(state.whitener.mean)
    arrays["whitener.transform_matrix"] = np.asarray(state.whitener.transform_matrix)
    return arrays


def _fit_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    result = frame.copy()
    if "model" not in result.columns and "label" in result.columns:
        result["model"] = result["label"].astype(str)
    if "source_group" not in result.columns:
        result["source_group"] = source
    if "prompt_key" not in result.columns:
        if "prompt_id" not in result.columns:
            raise ValueError("every fit frame requires prompt_id or prompt_key")
        result["prompt_key"] = source + "::" + result["prompt_id"].astype(str)
    if "prompt_id" not in result.columns:
        result["prompt_id"] = result["prompt_key"].astype(str)
    if "id" not in result.columns or "model" not in result.columns:
        raise ValueError("every frame requires id and model/label")
    result["id"] = result["id"].astype(str)
    result["model"] = result["model"].astype(str)
    result["prompt_id"] = result["prompt_id"].astype(str)
    result["prompt_key"] = result["prompt_key"].astype(str)
    result["source_group"] = result["source_group"].astype(str)
    return result


def _outer_fold_rows_r07_order(
    dev: pd.DataFrame,
    p1: pd.DataFrame,
    p2: pd.DataFrame,
    fold: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """R07's exact official, P1, P2 row concatenation without fixed-size asserts."""
    val_df = dev[dev["r06_dev_fold"].astype(int) == fold].copy().reset_index(drop=True)
    train_official = dev[dev["r06_dev_fold"].astype(int) != fold].copy()
    if set(val_df["prompt_id"].astype(str)).intersection(train_official["prompt_id"].astype(str)):
        raise ValueError("prompt overlap between fit and validation rows")
    columns = ["id", "prompt_id", "prompt_key", "model", "source_group"]
    parts = [train_official[columns]]
    if len(p1):
        parts.append(p1[columns])
    if len(p2):
        parts.append(p2[columns])
    train_df = pd.concat(parts, ignore_index=True)
    if set(val_df["id"].astype(str)).intersection(train_df["id"].astype(str)):
        raise ValueError("row ID overlap between fit and validation data")
    return train_df, val_df


def _labels_to_indices(labels: Sequence[str]) -> np.ndarray:
    try:
        return np.asarray([R07_LABEL_TO_IDX[str(label)] for label in labels], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"unknown canonical label: {exc.args[0]}") from exc


def _metrics_for_oof(dev: pd.DataFrame, oof: pd.DataFrame) -> dict[str, Any]:
    probs = normalize_probs(oof[[f"prob_{index}" for index in range(NUM_CLASSES)]].to_numpy(dtype=np.float64))
    result = evaluate_oof_probabilities(dev, probs, name="R08-F0")
    return {
        "balanced_accuracy_18": float(result["balanced_accuracy_18"]),
        "exact_hits": int(result["exact_hits"]),
        "multi_class_log_loss": float(result["multi_class_log_loss"]),
    }


def _package_metadata(device: str) -> dict[str, Any]:
    package_names = ("numpy", "pandas", "scikit-learn", "torch", "pyarrow")
    versions: dict[str, str | None] = {}
    for package in package_names:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return {"python": platform.python_version(), "platform": platform.platform(), "device": device, "packages": versions}


def _write_fit_artifacts(
    *,
    project_root: pathlib.Path,
    output_dir: pathlib.Path,
    cell_id: str,
    seed: int,
    fold: int,
    oof_fold: pd.DataFrame,
    model: R08ReadoutMLP,
    representation_state: R07FusedRepresentationFitState,
    train_trace: Mapping[str, Any],
    fit_ids: Sequence[str],
    preprocessing_seed: int,
) -> dict[str, str]:
    fit_dir = output_dir / cell_id / f"seed-{seed}" / f"fold-{fold}"
    fit_dir.mkdir(parents=True, exist_ok=True)
    oof_path = fit_dir / "oof.parquet"
    weights_path = fit_dir / "fit_state.npz"
    manifest_path = fit_dir / "fit_manifest.json"
    oof_sha = contracts.write_atomic_parquet(
        oof_path,
        oof_fold,
        "r08_oof_parquet",
        project_root=project_root,
    )
    weights_sha = contracts.write_atomic_npz(
        weights_path,
        _model_and_representation_arrays(model, representation_state),
        "r08_fit_npz",
        project_root=project_root,
    )
    fit_digest = hashlib.sha256("\n".join(map(str, fit_ids)).encode("utf-8")).hexdigest()
    prediction_digest = hashlib.sha256("\n".join(oof_fold["id"].astype(str)).encode("utf-8")).hexdigest()
    manifest = {
        "format": "ntl_r08_f0_fit_manifest_v1",
        "scope": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "cell_id": cell_id,
        "seed": int(seed),
        "fold": int(fold),
        "preprocessing_seed": int(preprocessing_seed),
        "head_seed": int(train_trace["head_seed"]),
        "permutation_seed": int(train_trace["permutation_seed"]),
        "initial_state_sha256": str(train_trace["initial_state_sha256"]),
        "batch_orders_sha256": str(train_trace["batch_orders_sha256"]),
        "fit_ids_sha256": fit_digest,
        "prediction_ids_sha256": prediction_digest,
        "files": {
            "oof": {"path": "oof.parquet", "sha256": oof_sha},
            "fit_state": {"path": "fit_state.npz", "sha256": weights_sha},
        },
        "metadata": _package_metadata(str(train_trace["device"])),
    }
    contracts.write_atomic_json(
        manifest_path,
        manifest,
        "r08_manifest_json",
        project_root=project_root,
    )
    return {"oof_sha256": oof_sha, "fit_state_sha256": weights_sha}


def _contrast(
    metrics: Mapping[str, Mapping[str, Any]],
    left: str,
    right: str,
) -> dict[str, float]:
    return {
        "balanced_accuracy_18": float(metrics[left]["balanced_accuracy_18"] - metrics[right]["balanced_accuracy_18"]),
        "multi_class_log_loss": float(metrics[left]["multi_class_log_loss"] - metrics[right]["multi_class_log_loss"]),
    }


def _f0_contrasts(cell_metrics: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    raw_ce = "r08_01_f0_raw_ce"
    raw_supcon = "r08_02_f0_raw_supcon"
    white_ce = "r08_03_f0_whitened_ce"
    white_supcon = "r08_04_f0_whitened_supcon"
    z_x_ce = _contrast(cell_metrics, white_ce, raw_ce)
    z_x_supcon = _contrast(cell_metrics, white_supcon, raw_supcon)
    supcon_ce_raw = _contrast(cell_metrics, raw_supcon, raw_ce)
    supcon_ce_white = _contrast(cell_metrics, white_supcon, white_ce)
    return {
        "Z_minus_X": {"ce_only": z_x_ce, "ce_supcon_random_neg": z_x_supcon},
        "SupCon_minus_CE": {"raw_X": supcon_ce_raw, "whitened_Z": supcon_ce_white},
        "difference_in_differences": {
            metric: float(supcon_ce_white[metric] - supcon_ce_raw[metric])
            for metric in ("balanced_accuracy_18", "multi_class_log_loss")
        },
    }


def run_f0_factorial(
    dev_df: pd.DataFrame,
    p1_df: pd.DataFrame,
    p2_df: pd.DataFrame,
    row_index: pd.DataFrame,
    mats: Mapping[str, np.ndarray],
    *,
    project_root: str | pathlib.Path = ".",
    seeds: Sequence[int] = F0_SEEDS,
    epochs: int = 45,
    pca_dim_per_backbone: int = 256,
    output_dir: str | pathlib.Path | None = None,
    device: str | torch.device | None = None,
    contention_monitor: contracts.ContentionMonitor | None = None,
) -> dict[str, Any]:
    """Run all four frozen F0 cells on supplied folds and return OOF/contrasts.

    ``mats`` rows follow ``row_index`` exactly. The caller must supply only
    approved frozen caches and the fit-eligible Dev/P1/P2 frames.
    """
    root = pathlib.Path(project_root).resolve()
    dev = _fit_frame(dev_df, "official")
    p1 = _fit_frame(p1_df, "p1") if len(p1_df) else pd.DataFrame(columns=["id", "prompt_id", "prompt_key", "model", "source_group"])
    p2 = _fit_frame(p2_df, "p2") if len(p2_df) else pd.DataFrame(columns=["id", "prompt_id", "prompt_key", "model", "source_group"])
    if "r06_dev_fold" not in dev.columns and "fold" in dev.columns:
        dev["r06_dev_fold"] = dev["fold"].astype(int)
    if "r06_dev_fold" not in dev.columns:
        raise ValueError("dev_df requires r06_dev_fold or fold")
    dev["r06_dev_fold"] = pd.to_numeric(dev["r06_dev_fold"], errors="raise").astype(int)
    if set(dev["r06_dev_fold"].unique()) != {0, 1, 2, 3, 4}:
        raise ValueError("F0 requires exactly the frozen five fold IDs 0..4")
    if dev["id"].duplicated().any() or row_index["id"].astype(str).duplicated().any():
        raise ValueError("duplicate Dev or cache row IDs")
    cache_ids = row_index["id"].astype(str).tolist()
    row_by_id = {rid: index for index, rid in enumerate(cache_ids)}
    required_mats = [name for name in BACKBONE_ORDER if name not in mats]
    if required_mats:
        raise ValueError(f"missing frozen backbone matrices: {required_mats}")
    for backbone in BACKBONE_ORDER:
        arr = np.asarray(mats[backbone])
        if arr.ndim != 2 or arr.dtype.hasobject or arr.shape[0] != len(row_index):
            raise ValueError(f"{backbone} must be an aligned numeric matrix")
    if not seeds:
        raise ValueError("at least one F0 seed is required")
    normalized_output: pathlib.Path | None = None
    chosen_device, contention_monitor = _resolve_safe_device(device, contention_monitor)
    if output_dir is not None:
        raw_output = pathlib.Path(output_dir)
        normalized_output = raw_output if raw_output.is_absolute() else root / raw_output
        normalized_output = normalized_output.resolve()

    result_cells: dict[str, dict[str, Any]] = {
        cell_id: {"seed_results": {}} for cell_id in CELL_SPECS
    }
    per_seed_contrasts: dict[int, dict[str, Any]] = {}
    overall_started = time.perf_counter()

    for seed_value in seeds:
        seed = int(seed_value)
        fold_outputs: dict[str, list[pd.DataFrame]] = {cell: [] for cell in CELL_SPECS}
        fit_records: dict[str, list[dict[str, Any]]] = {cell: [] for cell in CELL_SPECS}
        for fold in range(5):
            train_df, val_df = _outer_fold_rows_r07_order(dev, p1, p2, fold)
            try:
                fit_rows = np.asarray([row_by_id[rid] for rid in train_df["id"].astype(str)], dtype=np.int64)
                val_rows = np.asarray([row_by_id[rid] for rid in val_df["id"].astype(str)], dtype=np.int64)
            except KeyError as exc:
                raise ValueError(f"missing frozen vector row for ID {exc.args[0]}") from exc
            X_fit, X_val, representation_state = fit_r07_fused_representation(
                mats,
                fit_rows,
                val_rows,
                train_df,
                seed=seed,
                fold=fold,
                pca_dim_per_backbone=pca_dim_per_backbone,
            )
            Z_fit = representation_state.whitener.transform(X_fit)
            Z_val = representation_state.whitener.transform(X_val)
            if X_fit.shape[1] != INPUT_DIM or X_val.shape[1] != INPUT_DIM:
                raise ValueError(f"F0 representation must be {INPUT_DIM}-dimensional; got {X_fit.shape[1]}")
            y_fit = _labels_to_indices(train_df["model"].tolist())
            y_val = _labels_to_indices(val_df["model"].tolist())
            sample_weight = compute_d2_sample_weights(train_df)
            for cell_id, (mode, objective) in CELL_SPECS.items():
                X_objective = X_fit if mode == "X" else Z_fit
                V_objective = X_val if mode == "X" else Z_val
                model, trace = train_readout_fold(
                    X_objective,
                    y_fit,
                    sample_weight,
                    objective=objective,
                    seed=seed,
                    fold=fold,
                    epochs=epochs,
                    device=chosen_device,
                    contention_monitor=contention_monitor,
                )
                logits = predict_logits(model, V_objective)
                probabilities = _softmax_fp32(logits)
                fold_oof = pd.DataFrame(
                    {
                        "id": val_df["id"].astype(str).to_numpy(),
                        "prompt_id": val_df["prompt_id"].astype(str).to_numpy(),
                        "fold": np.full(len(val_df), fold, dtype=np.int64),
                        "y_true": val_df["model"].astype(str).to_numpy(),
                    }
                )
                for class_index in range(NUM_CLASSES):
                    fold_oof[f"prob_{class_index}"] = probabilities[:, class_index]
                    fold_oof[f"logit_{class_index}"] = logits[:, class_index]
                fold_outputs[cell_id].append(fold_oof)
                fit_record = {
                    **trace,
                    "cell_id": cell_id,
                    "preprocessing_seed": representation_state.preprocessing_seed,
                    "fit_ids": train_df["id"].astype(str).tolist(),
                    "prediction_ids": val_df["id"].astype(str).tolist(),
                }
                if normalized_output is not None:
                    digests = _write_fit_artifacts(
                        project_root=root,
                        output_dir=normalized_output,
                        cell_id=cell_id,
                        seed=seed,
                        fold=fold,
                        oof_fold=fold_oof,
                        model=model,
                        representation_state=representation_state,
                        train_trace=trace,
                        fit_ids=train_df["id"].astype(str).tolist(),
                        preprocessing_seed=representation_state.preprocessing_seed,
                    )
                    fit_record["artifact_digests"] = digests
                fit_records[cell_id].append(fit_record)

        seed_metrics: dict[str, dict[str, Any]] = {}
        for cell_id in CELL_SPECS:
            combined = pd.concat(fold_outputs[cell_id], ignore_index=True)
            position = {rid: index for index, rid in enumerate(dev["id"].astype(str))}
            if combined["id"].duplicated().any() or set(combined["id"].astype(str)) != set(position):
                raise ValueError(f"incomplete or duplicate OOF coverage for {cell_id}, seed {seed}")
            combined["_order"] = combined["id"].astype(str).map(position)
            combined = combined.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)
            metrics = _metrics_for_oof(dev, combined)
            seed_metrics[cell_id] = metrics
            result_cells[cell_id]["seed_results"][seed] = {
                "oof": combined,
                "metrics": metrics,
                "fits": fit_records[cell_id],
            }
            if normalized_output is not None:
                combined_sha = contracts.write_atomic_parquet(
                    normalized_output / cell_id / f"seed-{seed}" / "oof.parquet",
                    combined,
                    "r08_oof_parquet",
                    project_root=root,
                )
                result_cells[cell_id]["seed_results"][seed]["oof_sha256"] = combined_sha
        per_seed_contrasts[seed] = _f0_contrasts(seed_metrics)

    contrast_paths = list(per_seed_contrasts.values())
    mean_contrasts = {
        "Z_minus_X": {},
        "SupCon_minus_CE": {},
        "difference_in_differences": {},
    }
    for comparison in ("Z_minus_X", "SupCon_minus_CE"):
        sibling_keys = ("ce_only", "ce_supcon_random_neg") if comparison == "Z_minus_X" else ("raw_X", "whitened_Z")
        for sibling in sibling_keys:
            for metric in ("balanced_accuracy_18", "multi_class_log_loss"):
                mean_contrasts[comparison].setdefault(sibling, {})[metric] = float(
                    np.mean([item[comparison][sibling][metric] for item in contrast_paths])
                )
    for metric in ("balanced_accuracy_18", "multi_class_log_loss"):
        mean_contrasts["difference_in_differences"][metric] = float(
            np.mean([item["difference_in_differences"][metric] for item in contrast_paths])
        )

    summary: dict[str, Any] = {
        "format": "ntl_r08_f0_factorial_result_v1",
        "scope": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "seeds": [int(value) for value in seeds],
        "cells": result_cells,
        "contrasts_by_seed": per_seed_contrasts,
        "mean_contrast": mean_contrasts,
        "elapsed_seconds": float(time.perf_counter() - overall_started),
    }
    if normalized_output is not None:
        contrast_summary_sha = contracts.write_atomic_json(
            normalized_output / "contrast_summary.json",
            {
                "format": "ntl_r08_f0_contrast_summary_v1",
                "scope": contracts.SCOPE_TAG,
                "submission_clearance": contracts.SUBMISSION_CLEARANCE,
                "contrasts_by_seed": per_seed_contrasts,
                "mean_contrast": mean_contrasts,
            },
            "r08_report_json",
            project_root=root,
        )
        output_manifest = {
            "format": "ntl_r08_f0_run_manifest_v1",
            "scope": contracts.SCOPE_TAG,
            "submission_clearance": contracts.SUBMISSION_CLEARANCE,
            "seeds": [int(value) for value in seeds],
            "cells": list(CELL_SPECS),
            "pca_dim_per_backbone": int(pca_dim_per_backbone),
            "epochs": int(epochs),
            "batch_size": READOUT_BATCH_SIZE,
            "elapsed_seconds": summary["elapsed_seconds"],
            "contrast_summary_sha256": contrast_summary_sha,
            "metadata": _package_metadata(str(chosen_device)),
        }
        contracts.write_atomic_json(
            normalized_output / "run_manifest.json",
            output_manifest,
            "r08_manifest_json",
            project_root=root,
        )
    return summary


def _extract_probability_columns(frame: pd.DataFrame) -> np.ndarray:
    if all(f"prob_{label}" in frame.columns for label in R07_LABELS):
        columns = [f"prob_{label}" for label in R07_LABELS]
    elif all(label in frame.columns for label in R07_LABELS):
        columns = list(R07_LABELS)
    elif all(f"prob_{index}" in frame.columns for index in range(NUM_CLASSES)):
        columns = [f"prob_{index}" for index in range(NUM_CLASSES)]
    elif all(f"prob_{index:02d}" in frame.columns for index in range(NUM_CLASSES)):
        columns = [f"prob_{index:02d}" for index in range(NUM_CLASSES)]
    else:
        raise ValueError("OOF table does not contain canonical 18-way probabilities")
    return normalize_probs(frame[columns].to_numpy(dtype=np.float64))


def _label_value(value: Any) -> str:
    if isinstance(value, (int, np.integer)) or (isinstance(value, float) and float(value).is_integer()):
        index = int(value)
        if index < 0 or index >= NUM_CLASSES:
            raise ValueError(f"invalid canonical label index {index}")
        return str(R07_LABELS[index])
    label = str(value)
    if label not in R07_LABEL_TO_IDX:
        raise ValueError(f"invalid canonical label {label!r}")
    return label


def _frame_labels(frame: pd.DataFrame) -> np.ndarray:
    for column in ("y_true", "model", "label"):
        if column in frame.columns:
            return np.asarray([_label_value(value) for value in frame[column]], dtype=object)
    raise ValueError("OOF table must have y_true, model, or label")


def _align_oof_frame(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    source: str,
    compare_prompt: bool = True,
) -> pd.DataFrame:
    if "id" not in reference.columns or "id" not in candidate.columns:
        raise ValueError(f"{source} OOF requires id columns")
    ref = reference.copy()
    other = candidate.copy()
    ref["id"] = ref["id"].astype(str)
    other["id"] = other["id"].astype(str)
    if ref["id"].duplicated().any() or other["id"].duplicated().any():
        raise ValueError(f"duplicate IDs in {source} OOF")
    if set(ref["id"]) != set(other["id"]):
        raise ValueError(f"{source} OOF IDs do not exactly match canonical IDs")
    other = other.set_index("id", drop=False).loc[ref["id"].tolist()].reset_index(drop=True)
    if compare_prompt and "prompt_id" in ref.columns and "prompt_id" in other.columns:
        if not np.array_equal(ref["prompt_id"].astype(str).to_numpy(), other["prompt_id"].astype(str).to_numpy()):
            raise ValueError(f"{source} prompt_id alignment mismatch")
    if any(column in ref.columns for column in ("y_true", "model", "label")):
        ref_labels = _frame_labels(ref)
        other_labels = _frame_labels(other)
        if not np.array_equal(ref_labels, other_labels):
            raise ValueError(f"{source} canonical labels do not align by ID")
    return other


def _metric_summary(dev: pd.DataFrame, probabilities: np.ndarray, name: str) -> dict[str, Any]:
    metrics = evaluate_oof_probabilities(dev, probabilities, name=name)
    return {
        "exact_hits": int(metrics["exact_hits"]),
        "balanced_accuracy_18": float(metrics["balanced_accuracy_18"]),
        "multi_class_log_loss": float(metrics["multi_class_log_loss"]),
    }


_ARCHIVE_ROOTS = (
    "research/NTL-R07",
    "runs/NTL-R06A",
    "runs/NTL-R07",
    "research/NTL-R06A",
    "research/NTL-R06",
    # The registered 7g manifest includes these two R06 OOF directories.
    # Keep exceptions at the artifact directories, never at all of runs/NTL-R06.
    "runs/NTL-R06/R06_D2_b03_p1p2_2to1",
    "runs/NTL-R06/R06_D2_modernbert_p1p2_2to1_l4",
)


def _archive_allowlist(
    project_root: pathlib.Path,
    extra_allowed_roots: Sequence[str | pathlib.Path] = (),
) -> list[pathlib.Path]:
    """Return registered archive roots plus explicitly supplied test roots."""
    roots = [project_root / relative for relative in _ARCHIVE_ROOTS]
    for value in extra_allowed_roots:
        path = pathlib.Path(value)
        roots.append(path if path.is_absolute() else project_root / path)
    return roots


def _assert_under_archive_roots(
    paths: Sequence[str | pathlib.Path],
    archive_roots: Sequence[pathlib.Path],
) -> None:
    """Narrow broader built-in contract roles back to the registered archive roots."""
    resolved_roots: list[pathlib.Path] = []
    for root in archive_roots:
        try:
            resolved_roots.append(root.resolve(strict=True))
        except OSError:
            continue
    for path in paths:
        candidate = pathlib.Path(path).resolve(strict=True)
        if not any(candidate == root or root in candidate.parents for root in resolved_roots):
            raise ValueError(f"Artifact path is outside registered archive roots: {candidate}")


def _validated_manifest_json(
    path: str | pathlib.Path,
    *,
    project_root: pathlib.Path,
    archive_roots: Sequence[pathlib.Path],
    role: str = "r08_manifest_json",
) -> tuple[Mapping[str, Any], pathlib.Path]:
    validated_path = contracts.validate_artifact_path(
        path,
        role,
        project_root=project_root,
        extra_allowed_roots=archive_roots,
    )
    _assert_under_archive_roots([validated_path], archive_roots)
    manifest = contracts.load_validated_json(
        validated_path,
        role,
        project_root=project_root,
        extra_allowed_roots=archive_roots,
    )
    if not isinstance(manifest, Mapping):
        raise ValueError(f"manifest must be a JSON mapping: {path}")
    return manifest, validated_path


def _validate_manifest_file_entries(
    manifest: Mapping[str, Any],
    manifest_path: pathlib.Path,
    *,
    project_root: pathlib.Path,
    archive_roots: Sequence[pathlib.Path],
) -> dict[str, pathlib.Path]:
    """Validate every path declared by a file manifest without opening it."""
    records = manifest.get("files")
    if not isinstance(records, list):
        raise ValueError(f"manifest has no files list: {manifest_path}")
    normalized_records: list[dict[str, Any]] = []
    logical_names: list[str] = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"manifest file entry {index} is not a mapping: {manifest_path}")
        raw_path = record.get("path")
        if isinstance(raw_path, (str, pathlib.Path)) and pathlib.Path(raw_path).is_absolute():
            resolved_entry: str | pathlib.Path = raw_path
        elif isinstance(raw_path, (str, pathlib.Path)):
            resolved_entry = manifest_path.parent / pathlib.Path(raw_path)
        else:
            resolved_entry = raw_path
        suffix = pathlib.Path(raw_path).suffix.casefold() if isinstance(raw_path, (str, pathlib.Path)) else ""
        if suffix == ".json":
            role = "r08_manifest_json"
        elif suffix == ".csv":
            role = "split_csv"
        else:
            # Unsupported suffixes are rejected by the archived Parquet role.
            role = "archived_oof_parquet"
        normalized_records.append({"path": resolved_entry, "role": role})
        logical_names.append(str(raw_path))
    validated = contracts.validate_manifest_entries(
        {"files": normalized_records},
        project_root=project_root,
        role_map={},
        extra_allowed_roots=archive_roots,
    )
    _assert_under_archive_roots(validated, archive_roots)
    if len(set(logical_names)) != len(logical_names):
        raise ValueError(f"manifest contains duplicate file paths: {manifest_path}")
    return dict(zip(logical_names, validated, strict=True))


def _manifest_oof_digest(manifest: Mapping[str, Any], *, description: str) -> str:
    files = manifest.get("files")
    if not isinstance(files, list):
        raise ValueError(f"{description} manifest has no files list")
    for record in files:
        if isinstance(record, Mapping) and record.get("path") == "oof.parquet":
            digest = record.get("sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise ValueError(f"{description} manifest has an invalid OOF digest")
            return digest
    raise ValueError(f"{description} manifest has no oof.parquet digest")


def _validated_archived_oof(
    root: pathlib.Path,
    path: str | pathlib.Path,
    expected_sha: str,
    archive_roots: Sequence[pathlib.Path],
) -> tuple[pd.DataFrame, str]:
    validated_path = contracts.validate_artifact_path(
        path,
        "archived_oof_parquet",
        project_root=root,
        extra_allowed_roots=archive_roots,
    )
    _assert_under_archive_roots([validated_path], archive_roots)
    table = contracts.load_validated_parquet(
        validated_path,
        "archived_oof_parquet",
        project_root=root,
        expected_sha256=expected_sha,
        extra_allowed_roots=archive_roots,
    )
    # The validated loader hashes the same opened bytes and checks expected_sha.
    return table, expected_sha.casefold()


def verify_archived_r07_replay(
    project_root: str | pathlib.Path = ".",
    *,
    baseline_summary_path: str | pathlib.Path = "research/NTL-R06A/artifacts/unified_blend_summary.json",
    panel_manifest_path: str | pathlib.Path = "research/NTL-R07/panel_eval_final/artifact_manifest.json",
    c2_oof_path: str | pathlib.Path = "runs/NTL-R07/C/C2_patch_multiprototype_shrinkage/oof.parquet",
    a2_oof_path: str | pathlib.Path = "runs/NTL-R07/A2/A2_ctrl_random_neg_supcon/oof.parquet",
    extra_allowed_roots: Sequence[str | pathlib.Path] = (),
) -> dict[str, Any]:
    """Validate archived 7g/C2/A2 OOFs, then reconstruct fixed 7/8/9-voter pools.

    ``extra_allowed_roots`` is reserved for synthetic test fixtures. Normal
    replay is pinned to the five registered R06/R07 archive directories.
    Every OOF path is validated before the first OOF file is opened or hashed.
    """
    root = pathlib.Path(project_root).resolve()
    archive_roots = _archive_allowlist(root, extra_allowed_roots)
    datasets = contracts.verify_split_and_admission(root)
    dev = datasets["dev"].copy().sort_values("id", kind="stable").reset_index(drop=True)
    if "model" not in dev.columns:
        dev["model"] = dev["label"].astype(str)

    panel_path = pathlib.Path(panel_manifest_path)
    if not panel_path.is_absolute():
        panel_path = root / panel_path
    panel, panel_path = _validated_manifest_json(
        panel_path,
        project_root=root,
        archive_roots=archive_roots,
    )
    _validate_manifest_file_entries(
        panel,
        panel_path,
        project_root=root,
        archive_roots=archive_roots,
    )
    panel_inputs = panel.get("input_sha256", {})
    expected_baseline_sha = panel_inputs.get("baseline", {}).get("7g_source_manifest")
    expected_c2_sha = panel_inputs.get("candidates", {}).get("C2")
    expected_a2_sha = panel_inputs.get("candidates", {}).get("A2_ctrl_random_neg_supcon")
    if not all(isinstance(value, str) and len(value) == 64 for value in (expected_baseline_sha, expected_c2_sha, expected_a2_sha)):
        raise ValueError("R07 panel manifest is missing a baseline/C2/A2 SHA-256")

    baseline_path = pathlib.Path(baseline_summary_path)
    if not baseline_path.is_absolute():
        baseline_path = root / baseline_path
    baseline_path = contracts.validate_artifact_path(
        baseline_path,
        "r08_registry_json",
        project_root=root,
        extra_allowed_roots=archive_roots,
    )
    _assert_under_archive_roots([baseline_path], archive_roots)
    baseline = contracts.load_validated_json(
        baseline_path,
        "r08_registry_json",
        project_root=root,
        expected_sha256=expected_baseline_sha,
        extra_allowed_roots=archive_roots,
    )
    groups = baseline.get("groups") if isinstance(baseline, Mapping) else None
    sources = baseline.get("oof_sources") if isinstance(baseline, Mapping) else None
    if not isinstance(groups, Mapping) or len(groups) != 7 or not isinstance(sources, Mapping):
        raise ValueError("archived 7g manifest must define seven groups and OOF sources")

    seen_sources: set[str] = set()
    for group_name in sorted(groups):
        for source_name in groups[group_name]:
            if source_name in seen_sources:
                raise ValueError(f"R07 baseline source occurs in multiple groups: {source_name}")
            seen_sources.add(source_name)
            if source_name not in sources:
                raise ValueError(f"R07 source manifest is missing {source_name}")
        if not groups[group_name]:
            raise ValueError(f"R07 group {group_name} has no sources")
    if seen_sources != set(sources):
        raise ValueError("R07 baseline manifest contains ungrouped OOF sources")

    baseline_paths_manifest: dict[str, Any] = {}
    baseline_expected_sha: dict[str, str] = {}
    for source_name, source_info in sources.items():
        if not isinstance(source_info, Mapping):
            raise ValueError(f"R07 source manifest is malformed for {source_name}")
        source_path = source_info.get("relative_path")
        source_sha = source_info.get("file_sha256")
        if not isinstance(source_path, (str, pathlib.Path)) or not isinstance(source_sha, str) or len(source_sha) != 64:
            raise ValueError(f"R07 source manifest is incomplete for {source_name}")
        baseline_paths_manifest[str(source_name)] = {
            "relative_path": source_path,
            "role": "archived_oof_parquet",
        }
        baseline_expected_sha[str(source_name)] = source_sha
    validated_baseline_paths = contracts.validate_manifest_entries(
        {"oof_sources": baseline_paths_manifest},
        project_root=root,
        role_map={},
        extra_allowed_roots=archive_roots,
    )
    _assert_under_archive_roots(validated_baseline_paths, archive_roots)
    baseline_oof_paths = dict(
        zip(baseline_paths_manifest, validated_baseline_paths, strict=True)
    )

    c2_path = pathlib.Path(c2_oof_path)
    a2_path = pathlib.Path(a2_oof_path)
    if not c2_path.is_absolute():
        c2_path = root / c2_path
    if not a2_path.is_absolute():
        a2_path = root / a2_path
    c2_path = contracts.validate_artifact_path(
        c2_path,
        "archived_oof_parquet",
        project_root=root,
        extra_allowed_roots=archive_roots,
    )
    _assert_under_archive_roots([c2_path], archive_roots)
    a2_path = contracts.validate_artifact_path(
        a2_path,
        "archived_oof_parquet",
        project_root=root,
        extra_allowed_roots=archive_roots,
    )
    _assert_under_archive_roots([a2_path], archive_roots)
    c2_manifest, c2_manifest_path = _validated_manifest_json(
        c2_path.parent / "artifact_manifest.json",
        project_root=root,
        archive_roots=archive_roots,
    )
    a2_manifest, a2_manifest_path = _validated_manifest_json(
        a2_path.parent / "artifact_manifest.json",
        project_root=root,
        archive_roots=archive_roots,
    )
    c2_manifest_files = _validate_manifest_file_entries(
        c2_manifest,
        c2_manifest_path,
        project_root=root,
        archive_roots=archive_roots,
    )
    a2_manifest_files = _validate_manifest_file_entries(
        a2_manifest,
        a2_manifest_path,
        project_root=root,
        archive_roots=archive_roots,
    )
    c2_manifest_sha = _manifest_oof_digest(c2_manifest, description="C2")
    a2_manifest_sha = _manifest_oof_digest(a2_manifest, description="A2")
    if c2_manifest_sha != expected_c2_sha or a2_manifest_sha != expected_a2_sha:
        raise ValueError("R07 panel and adjacent OOF manifests disagree on C2/A2 SHA-256")

    # All panel, baseline, C2, and A2 manifest paths have now passed path,
    # suffix, symlink, and root validation. No OOF has been opened or hashed yet.
    c2_manifest_oof = c2_manifest_files.get("oof.parquet")
    a2_manifest_oof = a2_manifest_files.get("oof.parquet")
    if c2_manifest_oof is None or a2_manifest_oof is None:
        raise ValueError("C2/A2 manifests must declare oof.parquet")
    if c2_manifest_oof != c2_path or a2_manifest_oof != a2_path:
        raise ValueError("caller C2/A2 OOF paths do not match their validated manifests")

    baseline_voters: dict[str, np.ndarray] = {}
    source_hashes: dict[str, str] = {}
    for group_name in sorted(groups):
        group_members: list[np.ndarray] = []
        for source_name in groups[group_name]:
            source_oof, actual_sha = _validated_archived_oof(
                root,
                baseline_oof_paths[source_name],
                baseline_expected_sha[source_name],
                archive_roots,
            )
            aligned = _align_oof_frame(dev, source_oof, source=source_name)
            group_members.append(_extract_probability_columns(aligned))
            source_hashes[str(source_name)] = actual_sha
        baseline_voters[str(group_name)] = logpool_probs(group_members, eps=1e-12)

    c2_table, c2_actual_sha = _validated_archived_oof(
        root, c2_manifest_oof, c2_manifest_sha, archive_roots
    )
    a2_table, a2_actual_sha = _validated_archived_oof(
        root, a2_manifest_oof, a2_manifest_sha, archive_roots
    )
    c2_aligned = _align_oof_frame(dev, c2_table, source="C2")
    a2_aligned = _align_oof_frame(dev, a2_table, source="A2_ctrl_random_neg_supcon")
    c2_probs = _extract_probability_columns(c2_aligned)
    a2_probs = _extract_probability_columns(a2_aligned)
    source_hashes["C2"] = c2_actual_sha
    source_hashes["A2_ctrl_random_neg_supcon"] = a2_actual_sha

    voters_7 = [baseline_voters[name] for name in sorted(baseline_voters)]
    voters_8 = voters_7 + [c2_probs]
    voters_9 = voters_8 + [a2_probs]
    probs_7 = logpool_probs(voters_7, eps=1e-12)
    probs_8 = logpool_probs(voters_8, eps=1e-12)
    probs_9 = logpool_probs(voters_9, eps=1e-12)
    metrics = {
        "7g": _metric_summary(dev, probs_7, "7g"),
        "B8": _metric_summary(dev, probs_8, "B8"),
        "C9": _metric_summary(dev, probs_9, "C9"),
    }
    expected_hits = {"7g": 371, "B8": 384, "C9": 406}
    for name, hits in expected_hits.items():
        if metrics[name]["exact_hits"] != hits:
            raise ValueError(f"archived {name} hit count mismatch: {metrics[name]['exact_hits']} != {hits}")
    if not np.isclose(metrics["C9"]["balanced_accuracy_18"], 0.4511111111111112, atol=1e-12, rtol=0.0):
        raise ValueError("archived C9 balanced accuracy mismatch")
    if not np.isclose(metrics["C9"]["multi_class_log_loss"], 1.6987145069241831, atol=1e-12, rtol=0.0):
        raise ValueError("archived C9 log loss mismatch")

    a2_for_gate = pd.DataFrame(
        {
            "id": dev["id"].astype(str).to_numpy(),
            "prompt_id": dev["prompt_id"].astype(str).to_numpy(),
            "y_true": dev["model"].astype(str).to_numpy(),
        }
    )
    for index in range(NUM_CLASSES):
        a2_for_gate[f"prob_{index}"] = a2_probs[:, index]
    return {
        "status": "ARCHIVED_REPLAY_VERIFIED",
        "metrics": metrics,
        "sha256": source_hashes,
        "panel_manifest_sha256": contracts.sha256_file(
            panel_path,
            "r08_manifest_json",
            project_root=root,
            extra_allowed_roots=archive_roots,
        ),
        "probabilities": {"7g": probs_7, "B8": probs_8, "C9": probs_9, "A2": a2_probs},
        "b8_voters": voters_8,
        "archived_a2_oof": a2_for_gate,
        "dev": dev,
    }


def evaluate_fresh_row04_parity(
    fresh_row04_oof: pd.DataFrame,
    archived_a2_oof: pd.DataFrame,
    archived_b8_voters: Sequence[np.ndarray | pd.DataFrame] | Mapping[str, np.ndarray | pd.DataFrame],
    *,
    max_probability_diff: float = 5e-6,
    max_c9_log_loss_diff: float = 1e-6,
) -> dict[str, Any]:
    """Compare fresh row 04 with archived A2, separately replaying both C9 pools."""
    if not isinstance(fresh_row04_oof, pd.DataFrame) or not isinstance(archived_a2_oof, pd.DataFrame):
        raise TypeError("fresh and archived A2 OOFs must be pandas DataFrames")
    reference = fresh_row04_oof.copy().reset_index(drop=True)
    archived_aligned = _align_oof_frame(reference, archived_a2_oof, source="archived A2")
    fresh_probs = _extract_probability_columns(reference)
    archived_probs = _extract_probability_columns(archived_aligned)
    fresh_labels = _frame_labels(reference)
    archived_labels = _frame_labels(archived_aligned)
    if not np.array_equal(fresh_labels, archived_labels):
        raise ValueError("fresh and archived A2 labels do not align")

    voters = list(archived_b8_voters.values()) if isinstance(archived_b8_voters, Mapping) else list(archived_b8_voters)
    if len(voters) != 8:
        raise ValueError(f"exactly eight archived B8 voters are required, found {len(voters)}")
    aligned_voters: list[np.ndarray] = []
    for index, voter in enumerate(voters):
        if isinstance(voter, pd.DataFrame):
            aligned = _align_oof_frame(reference, voter, source=f"B8 voter {index}", compare_prompt=True)
            aligned_voters.append(_extract_probability_columns(aligned))
        else:
            probabilities = normalize_probs(np.asarray(voter, dtype=np.float64))
            if probabilities.shape != fresh_probs.shape:
                raise ValueError(f"B8 voter {index} shape does not align with fresh OOF")
            aligned_voters.append(probabilities)

    archive_c9 = logpool_probs(aligned_voters + [archived_probs], eps=1e-12)
    fresh_c9 = logpool_probs(aligned_voters + [fresh_probs], eps=1e-12)
    dev = pd.DataFrame({"id": reference["id"].astype(str).to_numpy(), "model": fresh_labels})
    archived_c9_metrics = _metric_summary(dev, archive_c9, "archived C9")
    fresh_c9_metrics = _metric_summary(dev, fresh_c9, "fresh C9")
    max_diff = float(np.max(np.abs(fresh_probs - archived_probs)))
    a2_argmax_diffs = int(np.count_nonzero(fresh_probs.argmax(axis=1) != archived_probs.argmax(axis=1)))
    c9_argmax_diffs = int(np.count_nonzero(fresh_c9.argmax(axis=1) != archive_c9.argmax(axis=1)))
    c9_ll_diff = float(fresh_c9_metrics["multi_class_log_loss"] - archived_c9_metrics["multi_class_log_loss"])
    exact = bool(np.array_equal(fresh_probs, archived_probs))
    numeric_pass = (
        max_diff <= max_probability_diff
        and a2_argmax_diffs == 0
        and c9_argmax_diffs == 0
        and abs(c9_ll_diff) <= max_c9_log_loss_diff
    )
    status = "BITWISE_PARITY" if exact else (
        "NUMERICAL_PARITY_PASS" if numeric_pass else "PARITY_MISMATCH_WITHHOLD_REPLICATION"
    )
    return {
        "status": status,
        "bitwise_parity": exact,
        "max_aligned_a2_probability_diff": max_diff,
        "a2_argmax_diffs": a2_argmax_diffs,
        "c9_argmax_diffs": c9_argmax_diffs,
        "archived_c9": archived_c9_metrics,
        "fresh_c9": fresh_c9_metrics,
        "c9_log_loss_diff_fresh_minus_archived": c9_ll_diff,
        "numerical_gate": {
            "max_probability_diff": float(max_probability_diff),
            "max_c9_log_loss_diff": float(max_c9_log_loss_diff),
            "passed": bool(numeric_pass),
        },
    }


__all__ = [
    "BACKBONE_ORDER",
    "CELL_SPECS",
    "F0_SEEDS",
    "R08ReadoutMLP",
    "R07FusedRepresentationFitState",
    "compute_d2_sample_weights",
    "compute_r07_supcon_loss",
    "evaluate_fresh_row04_parity",
    "fit_r07_fused_representation",
    "predict_logits",
    "predict_single_passage",
    "readout_parameter_counts",
    "run_f0_factorial",
    "train_readout_fold",
    "transform_single_r07_representation",
    "verify_archived_r07_replay",
]
