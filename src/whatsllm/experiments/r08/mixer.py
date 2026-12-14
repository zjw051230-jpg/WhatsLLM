"""R08 F1/F2 partitioned-PCA carrier and layer-wise style mixer.

The carrier is fitted on an explicitly supplied Official-train + P1 row set.
P2 is named separately at the API boundary and is checked never to intersect
that fit set. The readout runner may still include P2 in its D2-weighted loss.
All persisted arrays use numeric NPZ entries; no executable serialization is
used.
"""

from __future__ import annotations

import pathlib
import inspect
import stat
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn import functional as F

from whatsllm.experiments.r07.common import compute_d2_class_weights
from whatsllm.experiments.r08 import contracts


REPRESENTATIONS = ("all_depths_diffs", "l100_only")
GATE_MODES = ("learned", "uniform")
ATOM_DROPOUT = 0.10
GATE_KL_WEIGHT = 0.02
GATE_UNIFORM_FLOOR = 0.25
READOUT_PARAMETER_COUNT = 623_826
READOUT_WIDTHS = (1024, 384, 384)
BATCH_SIZE = 144
READOUT_DROPOUT = 0.25
_ROSTERS: dict[tuple[str, ...], tuple[int, ...]] = {
    contracts.BACKBONE_ORDER: (256, 256, 256, 256),
    contracts.BACKBONE_ORDER[:3]: (342, 341, 341),
    contracts.BACKBONE_ORDER[:2]: (512, 512),
}


class MixerFitStoppedError(RuntimeError):
    """Raised when a caller's stop callback requests an orderly fit stop."""


def _check_contention(monitor: Any | None, *, force: bool) -> None:
    if monitor is None:
        return
    check = getattr(monitor, "check", None)
    if not callable(check):
        raise TypeError("contention_monitor must provide a callable check method")
    try:
        parameters = inspect.signature(check).parameters.values()
        accepts_force = any(
            parameter.name == "force" or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )
    except (TypeError, ValueError):
        accepts_force = False
    if accepts_force:
        check(force=force)
    elif force and callable(getattr(monitor, "fit_boundary", None)):
        monitor.fit_boundary()
    else:
        check()


def _check_stop(stop_check: Callable[[], Any] | None) -> None:
    if stop_check is not None and bool(stop_check()):
        raise MixerFitStoppedError("Mixer fit stopped by stop_check")


def _ensure_artifact_leaf(
    artifact_dir: str | pathlib.Path,
    *,
    project_root: str | pathlib.Path,
) -> pathlib.Path:
    """Create a verified leaf below the R08 run allowlist without following links."""
    if contracts._raw_contains_traversal(artifact_dir):
        raise ValueError(f"Artifact directory traversal is forbidden: {artifact_dir}")
    canonical_root = contracts._project_root(project_root)
    raw = pathlib.Path(artifact_dir).expanduser()
    candidate = contracts._absolute_lexical(
        contracts._candidate_under_root_alias(
            raw,
            original_project_root=project_root,
            canonical_project_root=canonical_root,
        )
    )
    allowlisted_root = canonical_root / "runs" / "NTL-R08"
    if not contracts._within(candidate, allowlisted_root):
        raise ValueError(f"Mixer artifact directory must be inside {allowlisted_root}: {artifact_dir}")
    if contracts._is_forbidden_path(candidate, artifact_dir):
        raise ValueError(f"Protected mixer artifact directory is forbidden: {artifact_dir}")

    def ensure_directory(path: pathlib.Path) -> None:
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            path.mkdir()
            mode = path.lstat().st_mode
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise ValueError(f"Mixer artifact path contains a symlink or non-directory: {path}")

    # Establish the allowlisted root one component at a time so a pre-existing
    # symlink cannot redirect recursive creation outside the project root.
    runs_root = canonical_root / "runs"
    ensure_directory(runs_root)
    ensure_directory(allowlisted_root)
    contracts._assert_no_symlinks_and_regular(
        allowlisted_root, canonical_root, require_exists=True, final_directory=True
    )

    relative = candidate.relative_to(allowlisted_root)
    cursor = allowlisted_root
    for component in relative.parts:
        cursor = cursor / component
        try:
            mode = cursor.lstat().st_mode
        except FileNotFoundError:
            break
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise ValueError(f"Mixer artifact path contains a symlink or non-directory: {cursor}")
    candidate.mkdir(parents=True, exist_ok=True)
    if candidate == allowlisted_root:
        ensure_directory(candidate)
    else:
        contracts._assert_no_symlinks_and_regular(
            candidate, allowlisted_root, require_exists=True, final_directory=True
        )
    return candidate


def width_allocation(backbones: Sequence[str]) -> tuple[int, ...]:
    """Return the frozen per-backbone widths for an approved R08 roster."""
    roster = tuple(backbones)
    if roster not in _ROSTERS:
        unknown = sorted(set(roster) - set(contracts.BACKBONE_ORDER))
        if unknown:
            raise ValueError(f"Unknown backbone(s): {unknown}")
        raise ValueError(f"Unsupported R08 backbone roster/order: {roster!r}")
    widths = _ROSTERS[roster]
    if sum(widths) != 1024:
        raise AssertionError(f"R08 carrier width must be 1024, got {sum(widths)}")
    return widths


def _validate_representation(representation: str) -> str:
    if representation not in REPRESENTATIONS:
        raise ValueError(f"Unknown mixer representation/depth: {representation!r}")
    return representation


def _native_block_keys(representation: str) -> tuple[tuple[int, int], ...]:
    _validate_representation(representation)
    depths = (2,) if representation == "l100_only" else (0, 1, 2)
    return tuple((depth, pool) for depth in depths for pool in range(3))


def _native_atom_labels(representation: str) -> tuple[str, ...]:
    return tuple(
        f"native:{contracts.DEPTH_LABELS[depth]}:{contracts.POOL_LABELS[pool]}"
        for depth, pool in _native_block_keys(representation)
    )


def atom_labels(representation: str) -> tuple[str, ...]:
    """Return the canonical, depth-major atom labels for a representation."""
    labels = list(_native_atom_labels(representation))
    if representation == "all_depths_diffs":
        for high, low in ((1, 0), (2, 1)):
            for pool in range(3):
                labels.append(
                    f"difference:{contracts.DEPTH_LABELS[high]}-{contracts.DEPTH_LABELS[low]}:{contracts.POOL_LABELS[pool]}"
                )
    return tuple(labels)


def _indices(values: Sequence[int] | np.ndarray, *, name: str, n_rows: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"{name} must be a one-dimensional integer index array")
    arr = arr.astype(np.int64, copy=False)
    if np.any(arr < 0) or np.any(arr >= n_rows):
        raise ValueError(f"{name} contains an out-of-range row index")
    if len(np.unique(arr)) != len(arr):
        raise ValueError(f"{name} contains duplicate row indices")
    return arr


def _extract_backbone_blocks(
    raw: np.ndarray | Mapping[tuple[int, int], np.ndarray],
    backbone: str,
    *,
    representation: str,
) -> tuple[dict[tuple[int, int], np.ndarray], int]:
    """Read contract slices, or accept explicit block mappings for fixtures."""
    keys = _native_block_keys(representation)
    blocks: dict[tuple[int, int], np.ndarray] = {}
    if isinstance(raw, Mapping):
        unknown = set(raw) - {(depth, pool) for depth in range(3) for pool in range(3)}
        if unknown:
            raise ValueError(f"Unknown depth/pool block(s) for {backbone}: {unknown}")
        missing = set(keys) - set(raw)
        if missing:
            raise ValueError(f"Missing active depth/pool blocks for {backbone}: {sorted(missing)}")
        for key in keys:
            values = np.asarray(raw[key])
            if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] < 1:
                raise ValueError(f"Block {backbone}/{key} must be a non-empty 2-D array")
            if values.dtype.hasobject or not np.issubdtype(values.dtype, np.number):
                raise ValueError(f"Block {backbone}/{key} must be numeric")
            values = values.astype(np.float64, copy=False)
            if not np.isfinite(values).all():
                raise ValueError(f"Block {backbone}/{key} contains NaN or Inf")
            blocks[key] = values
        n_rows = next(iter(blocks.values())).shape[0]
    else:
        values = np.asarray(raw)
        # slice_backbone_block validates both the backbone name and exact frozen width.
        for key in keys:
            view = contracts.slice_backbone_block(values, backbone, *key)
            block = np.asarray(view, dtype=np.float64)
            if not np.isfinite(block).all():
                raise ValueError(f"Frozen block {backbone}/{key} contains NaN or Inf")
            blocks[key] = block
        n_rows = values.shape[0]
    if any(block.shape[0] != n_rows for block in blocks.values()):
        raise ValueError(f"Depth/pool row counts disagree for {backbone}")
    return blocks, n_rows


def _fit_safe_scaler(values: np.ndarray) -> StandardScaler:
    scaler = StandardScaler(copy=True)
    scaler.fit(np.asarray(values, dtype=np.float64))
    # sklearn already uses one for constants; make the contract explicit and
    # guard against future changes to its near-constant feature detection.
    zero = np.asarray(scaler.var_) == 0.0
    scaler.scale_[zero] = 1.0
    if not np.isfinite(scaler.mean_).all() or not np.isfinite(scaler.scale_).all():
        raise FloatingPointError("StandardScaler produced non-finite fit parameters")
    return scaler


def _row_role(value: Any) -> str:
    text = str(value).strip().casefold()
    if text in {"official", "official_train", "official-train", "dev"}:
        return "official"
    if text == "p1":
        return "p1"
    if text == "p2":
        return "p2"
    return text


def _validate_fit_partition(
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    row_pools: Sequence[Any],
    n_rows: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    official = _indices(official_train_indices, name="official_train_indices", n_rows=n_rows)
    p1 = _indices(p1_indices, name="p1_indices", n_rows=n_rows)
    p2 = _indices(p2_indices, name="p2_indices", n_rows=n_rows)
    excluded = _indices(excluded_fold_indices, name="excluded_fold_indices", n_rows=n_rows)
    sets = {"official_train": set(official), "P1": set(p1), "P2": set(p2), "excluded_fold": set(excluded)}
    names = tuple(sets)
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = sets[left] & sets[right]
            if overlap:
                raise ValueError(f"Row partition overlap between {left} and {right}: {sorted(overlap)[:5]}")
    fit_rows = np.concatenate((official, p1))
    if len(fit_rows) == 0:
        raise ValueError("Carrier fitting requires Official-train and P1 rows")
    if set(fit_rows) & sets["P2"] or set(fit_rows) & sets["excluded_fold"]:
        raise AssertionError("P2 or excluded-fold row entered mixer carrier fitting")
    pools = np.asarray(row_pools, dtype=object)
    if pools.ndim != 1 or len(pools) != n_rows:
        raise ValueError("row_pools must name the source pool for every input row")
    for indices, expected, label in (
        (official, "official", "official_train_indices"),
        (p1, "p1", "p1_indices"),
        (p2, "p2", "p2_indices"),
    ):
        bad = [int(index) for index in indices if _row_role(pools[index]) != expected]
        if bad:
            raise ValueError(f"{label} includes rows not marked {expected}: {bad[:5]}")
    if any(_row_role(pools[index]) == "p2" for index in fit_rows):
        raise AssertionError("P2 row entered mixer carrier fitting")
    bad_excluded = [int(index) for index in excluded if _row_role(pools[index]) != "official"]
    if bad_excluded:
        raise ValueError(f"Excluded-fold rows must be Official rows: {bad_excluded[:5]}")
    return official, p1, p2, excluded, fit_rows


@dataclass
class BackboneCarrier:
    backbone: str
    width: int
    block_keys: tuple[tuple[int, int], ...]
    scaler: StandardScaler
    pca: PCA
    block_slices: dict[tuple[int, int], slice]
    diff_scalers: dict[tuple[int, int, int], StandardScaler]
    active_differences: tuple[tuple[int, int, int], ...]


@dataclass
class MixerCarrier:
    backbones: tuple[str, ...]
    widths: tuple[int, ...]
    representation: str
    prep_seed: int
    fit_row_indices: np.ndarray
    official_train_indices: np.ndarray
    p1_indices: np.ndarray
    p2_indices: np.ndarray
    excluded_fold_indices: np.ndarray
    per_backbone: dict[str, BackboneCarrier]

    @property
    def input_dim(self) -> int:
        return sum(self.widths)


@dataclass
class MixerAtomTransform(Mapping[str, np.ndarray]):
    """Unit-normalized per-row atoms plus their projected zero-vector rates."""

    atoms_by_backbone: dict[str, np.ndarray]
    zero_vector_rates: dict[str, float]
    atom_zero_vector_rates: dict[str, tuple[float, ...]]

    def __getitem__(self, key: str) -> np.ndarray:
        return self.atoms_by_backbone[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.atoms_by_backbone)

    def __len__(self) -> int:
        return len(self.atoms_by_backbone)


def fit_mixer_carrier(
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    *,
    p2_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    row_pools: Sequence[Any],
    backbones: Sequence[str] | None = None,
    representation: str = "all_depths_diffs",
    prep_seed: int = 20261207,
) -> MixerCarrier:
    """Fit fold-local FP64 scalers and randomized PCA using Official train + P1.

    The full row-index namespace is shared by all feature matrices. P2 and
    held-out rows must be supplied explicitly so overlap is rejected before
    any estimator is fitted.
    """
    representation = _validate_representation(representation)
    if not isinstance(raw_by_backbone, Mapping) or not raw_by_backbone:
        raise ValueError("raw_by_backbone must be a non-empty mapping")
    requested = tuple(backbones) if backbones is not None else tuple(
        name for name in contracts.BACKBONE_ORDER if name in raw_by_backbone
    )
    widths = width_allocation(requested)
    unknown_inputs = set(raw_by_backbone) - set(contracts.BACKBONE_ORDER)
    if unknown_inputs:
        raise ValueError(f"Unknown input backbone(s): {sorted(unknown_inputs)}")
    missing = set(requested) - set(raw_by_backbone)
    if missing:
        raise ValueError(f"Missing active backbone(s): {sorted(missing)}")
    extracted: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    n_rows: int | None = None
    for backbone in requested:
        blocks, count = _extract_backbone_blocks(
            raw_by_backbone[backbone], backbone, representation=representation
        )
        if n_rows is None:
            n_rows = count
        elif count != n_rows:
            raise ValueError("All backbone matrices must use the same aligned row order")
        extracted[backbone] = blocks
    assert n_rows is not None
    official, p1, p2, excluded, fit_rows = _validate_fit_partition(
        official_train_indices=official_train_indices,
        p1_indices=p1_indices,
        p2_indices=p2_indices,
        excluded_fold_indices=excluded_fold_indices,
        row_pools=row_pools,
        n_rows=n_rows,
    )

    fitted: dict[str, BackboneCarrier] = {}
    block_keys = _native_block_keys(representation)
    for backbone, target_width in zip(requested, widths, strict=True):
        blocks = extracted[backbone]
        feature_parts = [blocks[key][fit_rows] for key in block_keys]
        offsets: dict[tuple[int, int], slice] = {}
        position = 0
        for key, block in zip(block_keys, feature_parts, strict=True):
            offsets[key] = slice(position, position + block.shape[1])
            position += block.shape[1]
        concatenated = np.concatenate(feature_parts, axis=1).astype(np.float64, copy=False)
        if min(concatenated.shape) <= target_width:
            raise ValueError(
                f"PCA width {target_width} for {backbone} requires more than {target_width} fit rows and coordinates; got {concatenated.shape}"
            )
        scaler = _fit_safe_scaler(concatenated)
        scaled = scaler.transform(concatenated).astype(np.float64, copy=False)
        pca = PCA(n_components=target_width, whiten=False, svd_solver="randomized", random_state=int(prep_seed))
        pca.fit(scaled)
        if pca.components_.shape != (target_width, concatenated.shape[1]):
            raise AssertionError("PCA loading matrix has an unexpected shape")
        if not all(np.isfinite(value).all() for value in (pca.components_, pca.mean_)):
            raise FloatingPointError("PCA fit produced non-finite parameters")

        differences: list[tuple[int, int, int]] = []
        diff_scalers: dict[tuple[int, int, int], StandardScaler] = {}
        if representation == "all_depths_diffs":
            for high, low in ((1, 0), (2, 1)):
                for pool in range(3):
                    diff_key = (high, low, pool)
                    raw_diff = blocks[(high, pool)] - blocks[(low, pool)]
                    diff_scalers[diff_key] = _fit_safe_scaler(raw_diff[fit_rows])
                    differences.append(diff_key)
        fitted[backbone] = BackboneCarrier(
            backbone=backbone,
            width=target_width,
            block_keys=block_keys,
            scaler=scaler,
            pca=pca,
            block_slices=offsets,
            diff_scalers=diff_scalers,
            active_differences=tuple(differences),
        )

    return MixerCarrier(
        backbones=requested,
        widths=widths,
        representation=representation,
        prep_seed=int(prep_seed),
        fit_row_indices=fit_rows.copy(),
        official_train_indices=official.copy(),
        p1_indices=p1.copy(),
        p2_indices=p2.copy(),
        excluded_fold_indices=excluded.copy(),
        per_backbone=fitted,
    )


def _unit_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    zero = norms[..., 0] < 1e-8
    return values / np.maximum(norms, 1e-8), zero


def transform_mixer_atoms(
    carrier: MixerCarrier,
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    rows: Sequence[int] | np.ndarray | None = None,
) -> MixerAtomTransform:
    """Project and unit-normalize each native and adjacent-difference atom."""
    if not isinstance(carrier, MixerCarrier):
        raise TypeError("carrier must be returned by fit_mixer_carrier")
    atoms: dict[str, np.ndarray] = {}
    zero_rates: dict[str, float] = {}
    atom_rates: dict[str, tuple[float, ...]] = {}
    for backbone in carrier.backbones:
        if backbone not in raw_by_backbone:
            raise ValueError(f"Missing transform features for {backbone}")
        blocks, n_rows = _extract_backbone_blocks(
            raw_by_backbone[backbone], backbone, representation=carrier.representation
        )
        row_idx = np.arange(n_rows, dtype=np.int64) if rows is None else _indices(rows, name="rows", n_rows=n_rows)
        fit = carrier.per_backbone[backbone]
        units: list[np.ndarray] = []
        zero_flags: list[np.ndarray] = []
        for key in fit.block_keys:
            section = fit.block_slices[key]
            # The one fitted scaler spans the concatenated native coordinates;
            # transform the matching partition with its stored FP64 parameters.
            scaled_block = (blocks[key][row_idx] - fit.scaler.mean_[section]) / fit.scaler.scale_[section]
            pca_mean = fit.pca.mean_[section]
            loading = fit.pca.components_[:, section].T
            projected = (scaled_block - pca_mean) @ loading
            normalized, zero = _unit_rows(projected)
            units.append(normalized)
            zero_flags.append(zero)
        for high, low, pool in fit.active_differences:
            raw_diff = blocks[(high, pool)][row_idx] - blocks[(low, pool)][row_idx]
            scaled_diff = fit.diff_scalers[(high, low, pool)].transform(raw_diff)
            loading = fit.pca.components_[:, fit.block_slices[(high, pool)]].T
            projected = scaled_diff @ loading
            normalized, zero = _unit_rows(projected)
            units.append(normalized)
            zero_flags.append(zero)
        matrix = np.stack(units, axis=1).astype(np.float32)
        zero_matrix = np.stack(zero_flags, axis=1)
        if matrix.shape != (len(row_idx), len(atom_labels(carrier.representation)), fit.width):
            raise AssertionError(f"Atom tensor has wrong shape for {backbone}: {matrix.shape}")
        if not np.isfinite(matrix).all():
            raise FloatingPointError(f"Transformed atoms contain NaN or Inf for {backbone}")
        atoms[backbone] = matrix
        per_atom_rates = tuple(float(value) for value in zero_matrix.mean(axis=0))
        atom_rates[backbone] = per_atom_rates
        zero_rates[backbone] = float(zero_matrix.mean())
    return MixerAtomTransform(atoms, zero_rates, atom_rates)


def _check_atom_mapping(atoms_by_backbone: Mapping[str, Any]) -> tuple[tuple[str, ...], int, int, np.dtype[Any]]:
    if not isinstance(atoms_by_backbone, Mapping) or not atoms_by_backbone:
        raise ValueError("atoms_by_backbone must be a non-empty mapping")
    backbones = tuple(name for name in contracts.BACKBONE_ORDER if name in atoms_by_backbone)
    if set(backbones) != set(atoms_by_backbone):
        raise ValueError(f"Unknown backbone(s): {sorted(set(atoms_by_backbone) - set(backbones))}")
    widths = width_allocation(backbones)
    n_rows: int | None = None
    dtype: np.dtype[Any] | None = None
    atom_counts: set[int] = set()
    for backbone, width in zip(backbones, widths, strict=True):
        array = np.asarray(atoms_by_backbone[backbone])
        if array.ndim != 3 or array.shape[1] not in (3, 15) or array.shape[2] != width:
            raise ValueError(f"Atoms for {backbone} must have shape (N, 3|15, {width})")
        if array.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError("Atoms must be float32 or float64")
        atom_counts.add(array.shape[1])
        if not np.isfinite(array).all():
            raise ValueError(f"Atoms for {backbone} contain NaN or Inf")
        if n_rows is None:
            n_rows, dtype = array.shape[0], array.dtype
        elif array.shape[0] != n_rows:
            raise ValueError("All atom tensors must share the same row count")
        elif array.dtype != dtype:
            raise ValueError("All atom tensors must use the same floating dtype")
    assert n_rows is not None and dtype is not None
    if len(atom_counts) != 1:
        raise ValueError("All active backbones must use the same mixer representation")
    return backbones, n_rows, sum(widths), dtype


def compose_uniform_carrier(atoms_by_backbone: Mapping[str, np.ndarray]) -> np.ndarray:
    """Compose the deterministic no-dropout uniform 1024-D carrier."""
    backbones, n_rows, total_width, dtype = _check_atom_mapping(atoms_by_backbone)
    if total_width != 1024:
        raise AssertionError(f"Uniform carrier width is {total_width}, expected 1024")
    outputs: list[np.ndarray] = []
    for backbone in backbones:
        atoms = np.asarray(atoms_by_backbone[backbone], dtype=dtype)
        unit_atoms, _ = _unit_rows(atoms)
        mean = unit_atoms.mean(axis=1)
        unit_mean, _ = _unit_rows(mean)
        outputs.append(unit_mean.astype(dtype, copy=False))
    output = np.concatenate(outputs, axis=1)
    if output.shape != (n_rows, 1024) or not np.isfinite(output).all():
        raise AssertionError("Uniform carrier dimension/finite invariant failed")
    return output


def sample_atom_masks(
    batch_size: int,
    backbones: Sequence[str],
    m: int | Mapping[str, int],
    p: float = ATOM_DROPOUT,
    rng: np.random.Generator | None = None,
) -> dict[str, np.ndarray]:
    """Sample independent row/atom masks using a caller-owned mask RNG."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    roster = tuple(backbones)
    width_allocation(roster)
    if float(p) != ATOM_DROPOUT:
        raise ValueError(f"R08 atom dropout is frozen at {ATOM_DROPOUT}")
    counts = {name: int(m[name]) for name in roster} if isinstance(m, Mapping) else {name: int(m) for name in roster}
    if any(value not in (3, 15) for value in counts.values()):
        raise ValueError("Each backbone must have 3 or 15 atoms")
    generator = rng if rng is not None else np.random.default_rng()
    result: dict[str, np.ndarray] = {}
    for name in roster:
        mask = (generator.random((batch_size, counts[name])) >= p).astype(np.float32)
        all_dropped = mask.sum(axis=1) == 0
        mask[all_dropped] = 1.0
        result[name] = mask
    return result


class LayerwiseStyleMixer(nn.Module):
    """Per-backbone atom gates, dropout masks, and a fixed 1024-D carrier."""

    def __init__(
        self,
        backbones: Sequence[str],
        *,
        representation: str = "all_depths_diffs",
        gate_mode: str = "learned",
        atom_dropout: float = ATOM_DROPOUT,
    ) -> None:
        super().__init__()
        self.backbones = tuple(backbones)
        self.widths = width_allocation(self.backbones)
        self.representation = _validate_representation(representation)
        if gate_mode not in GATE_MODES:
            raise ValueError(f"Unknown gate mode: {gate_mode!r}")
        if float(atom_dropout) != ATOM_DROPOUT:
            raise ValueError(f"R08 atom dropout is frozen at {ATOM_DROPOUT}")
        self.gate_mode = gate_mode
        self.atom_dropout = float(atom_dropout)
        self.labels = atom_labels(self.representation)
        self.atom_counts = {backbone: len(self.labels) for backbone in self.backbones}
        # Uniform mixers have no trainable gates, but still need to follow
        # the readout's device and dtype when moved as part of the model.
        self.register_buffer("_device_anchor", torch.empty(0), persistent=False)
        self.gate_logits = nn.ParameterDict()
        if gate_mode == "learned":
            for backbone in self.backbones:
                self.gate_logits[backbone] = nn.Parameter(torch.zeros(self.atom_counts[backbone]))
        expected_gates = {contracts.BACKBONE_ORDER: 60, contracts.BACKBONE_ORDER[:3]: 45, contracts.BACKBONE_ORDER[:2]: 30}.get(self.backbones, 0)
        actual_gates = sum(parameter.numel() for parameter in self.parameters())
        expected = expected_gates if gate_mode == "learned" else 0
        if actual_gates != expected:
            raise AssertionError(f"Gate parameter count mismatch: {actual_gates} != {expected}")

    @property
    def gate_parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def gates(self) -> dict[str, torch.Tensor]:
        values: dict[str, torch.Tensor] = {}
        for backbone in self.backbones:
            count = self.atom_counts[backbone]
            if self.gate_mode == "uniform":
                values[backbone] = torch.full_like(
                    torch.empty(count), 1.0 / count, device=self._device(), dtype=self._dtype()
                )
            else:
                logits = self.gate_logits[backbone]
                values[backbone] = (1.0 - GATE_UNIFORM_FLOOR) * torch.softmax(logits, dim=0) + GATE_UNIFORM_FLOOR / count
        return values

    def _device(self) -> torch.device:
        try:
            return next(self.parameters()).device
        except StopIteration:
            return self._device_anchor.device

    def _dtype(self) -> torch.dtype:
        try:
            return next(self.parameters()).dtype
        except StopIteration:
            return self._device_anchor.dtype

    def gate_regularization(self) -> torch.Tensor:
        gates = self.gates()
        terms = []
        for backbone, gate in gates.items():
            if self.gate_mode == "uniform":
                terms.append(gate.sum() * 0.0)
                continue
            uniform = 1.0 / gate.numel()
            terms.append(torch.sum(gate * torch.log(gate / uniform)))
        if not terms:
            return torch.zeros((), device=self._device(), dtype=self._dtype())
        return torch.stack(terms).mean()

    def forward(
        self,
        atoms_by_backbone: Mapping[str, torch.Tensor | np.ndarray],
        *,
        atom_masks: Mapping[str, torch.Tensor | np.ndarray] | None = None,
        training: bool | None = None,
        return_details: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, Any]]:
        training_now = self.training if training is None else bool(training)
        if set(atoms_by_backbone) != set(self.backbones):
            raise ValueError("Atom backbone roster does not match mixer roster")
        outputs: list[torch.Tensor] = []
        effective_gates: dict[str, torch.Tensor] = {}
        used_masks: dict[str, torch.Tensor] = {}
        n_rows: int | None = None
        for backbone, width in zip(self.backbones, self.widths, strict=True):
            atoms = torch.as_tensor(atoms_by_backbone[backbone], device=self._device(), dtype=self._dtype())
            count = self.atom_counts[backbone]
            if atoms.ndim != 3 or atoms.shape[1:] != (count, width):
                raise ValueError(f"Atom tensor for {backbone} must have shape (N, {count}, {width})")
            if not torch.isfinite(atoms).all():
                raise FloatingPointError(f"Atom tensor for {backbone} contains NaN or Inf")
            n_rows = atoms.shape[0] if n_rows is None else n_rows
            if atoms.shape[0] != n_rows:
                raise ValueError("Atom tensors have different batch sizes")
            atom_units = F.normalize(atoms, p=2.0, dim=-1, eps=1e-8)
            base_gate = self.gates()[backbone]
            if training_now and self.atom_dropout > 0.0:
                if atom_masks is not None and backbone in atom_masks:
                    mask = torch.as_tensor(atom_masks[backbone], device=atoms.device, dtype=atoms.dtype)
                else:
                    mask = torch.as_tensor(
                        sample_atom_masks(
                            atoms.shape[0], (backbone,), count, self.atom_dropout, np.random.default_rng()
                        )[backbone],
                        device=atoms.device,
                        dtype=atoms.dtype,
                    )
            else:
                mask = torch.ones((atoms.shape[0], count), device=atoms.device, dtype=atoms.dtype)
            if mask.shape != (atoms.shape[0], count) or not torch.isfinite(mask).all():
                raise ValueError(f"Atom mask for {backbone} has wrong shape or non-finite values")
            if not torch.all((mask == 0) | (mask == 1)):
                raise ValueError(f"Atom mask for {backbone} must be binary")
            all_dropped = mask.sum(dim=-1, keepdim=True) == 0
            mask = torch.where(all_dropped, torch.ones_like(mask), mask)
            gate_eff = base_gate.unsqueeze(0) * mask
            denominator = gate_eff.sum(dim=-1, keepdim=True)
            if torch.any(denominator <= 0):
                raise AssertionError("Atom-mask recovery failed to restore positive gate mass")
            gate_eff = gate_eff / denominator
            mixed = torch.sum(gate_eff.unsqueeze(-1) * atom_units, dim=1)
            mixed = F.normalize(mixed, p=2.0, dim=-1, eps=1e-8)
            if not torch.isfinite(mixed).all() or not torch.allclose(
                gate_eff.sum(dim=1), torch.ones(atoms.shape[0], device=atoms.device, dtype=atoms.dtype), atol=1e-6
            ):
                raise AssertionError("Mixer finite-value or effective-gate normalization invariant failed")
            outputs.append(mixed)
            effective_gates[backbone] = gate_eff
            used_masks[backbone] = mask
        carrier = torch.cat(outputs, dim=-1)
        if carrier.shape != (int(n_rows or 0), 1024) or not torch.isfinite(carrier).all():
            raise AssertionError(f"Mixer output must be finite (N,1024), got {tuple(carrier.shape)}")
        if return_details:
            return carrier, {"effective_gates": effective_gates, "masks": used_masks, "gates": self.gates()}
        return carrier


class MixerReadoutModel(nn.Module):
    """Layer-wise mixer followed by the frozen R07 1024→384→384 readout."""

    def __init__(
        self,
        mixer: LayerwiseStyleMixer,
        *,
        hidden_dim: int = 384,
        proj_dim: int = 192,
        num_classes: int = contracts.NUM_CLASSES,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if not isinstance(mixer, LayerwiseStyleMixer):
            raise TypeError("mixer must be a LayerwiseStyleMixer")
        if (
            sum(mixer.widths) != 1024
            or hidden_dim != 384
            or proj_dim != 192
            or num_classes != 18
            or float(dropout) != READOUT_DROPOUT
        ):
            raise ValueError("R08 mixer readout is frozen at 1024/384/384, 192-D projection, 18 logits, and 0.25 dropout")
        self.mixer = mixer
        self.backbone = nn.Sequential(
            nn.Linear(1024, hidden_dim),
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
        readout_count = sum(
            parameter.numel()
            for module in (self.backbone, self.proj, self.head)
            for parameter in module.parameters()
        )
        if readout_count != READOUT_PARAMETER_COUNT:
            raise AssertionError(f"Common readout has {readout_count} parameters, expected {READOUT_PARAMETER_COUNT}")

    @property
    def parameter_counts(self) -> dict[str, int]:
        gate_count = self.mixer.gate_parameter_count
        total = sum(parameter.numel() for parameter in self.parameters())
        expected_total = READOUT_PARAMETER_COUNT + gate_count
        if total != expected_total:
            raise AssertionError(f"Total parameter count mismatch: {total} != {expected_total}")
        return {"readout": READOUT_PARAMETER_COUNT, "gates": gate_count, "total": total}

    def forward(
        self,
        atoms_by_backbone: Mapping[str, torch.Tensor | np.ndarray],
        *,
        atom_masks: Mapping[str, torch.Tensor | np.ndarray] | None = None,
        operator_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
        return_carrier: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        carrier = self.mixer(atoms_by_backbone, atom_masks=atom_masks)
        assert isinstance(carrier, torch.Tensor)
        if self.training:
            if operator_fn is not None:
                carrier = operator_fn(carrier)
                if carrier.shape[-1] != 1024 or not torch.isfinite(carrier).all():
                    raise ValueError("External operator must return a finite 1024-D tensor")
            hidden = self.backbone(carrier)
            embedding = F.normalize(self.proj(hidden), p=2.0, dim=-1, eps=1e-12)
            logits = self.head(hidden)
        else:
            # Fixed row-wise evaluation makes a passage's FP32 result
            # independent of the other rows that share the API call.
            carriers: list[torch.Tensor] = []
            logits_rows: list[torch.Tensor] = []
            embeddings: list[torch.Tensor] = []
            for row in carrier.split(1, dim=0):
                row_carrier = operator_fn(row) if operator_fn is not None else row
                if row_carrier.shape != (1, 1024) or not torch.isfinite(row_carrier).all():
                    raise ValueError("External operator must return a finite 1024-D tensor")
                row_hidden = self.backbone(row_carrier)
                embeddings.append(F.normalize(self.proj(row_hidden), p=2.0, dim=-1, eps=1e-12))
                logits_rows.append(self.head(row_hidden))
                carriers.append(row_carrier)
            carrier = torch.cat(carriers, dim=0)
            logits = torch.cat(logits_rows, dim=0)
            embedding = torch.cat(embeddings, dim=0)
        if not torch.isfinite(logits).all() or not torch.isfinite(embedding).all():
            raise FloatingPointError("Readout produced NaN or Inf")
        if return_carrier:
            return logits, embedding, carrier
        return logits, embedding


def _encode_labels(labels: Sequence[Any] | np.ndarray, rows: np.ndarray) -> np.ndarray:
    values = np.asarray(labels)
    if values.ndim != 1:
        raise ValueError("labels must be a one-dimensional array")
    if len(values) <= int(rows.max(initial=-1)):
        raise ValueError("labels do not cover all selected row indices")
    if np.issubdtype(values.dtype, np.integer):
        encoded = values[rows].astype(np.int64)
    else:
        try:
            encoded = np.asarray([contracts.LABEL_TO_IDX[str(value)] for value in values[rows]], dtype=np.int64)
        except KeyError as exc:
            raise ValueError(f"Unknown canonical class label: {exc.args[0]!r}") from exc
    if np.any(encoded < 0) or np.any(encoded >= contracts.NUM_CLASSES):
        raise ValueError("labels must be canonical class indices 0..17")
    return encoded


def _class_family_indices() -> np.ndarray:
    family_order = {name: index for index, name in enumerate(sorted(set(contracts.FAMILY_MAP.values())))}
    return np.asarray([family_order[contracts.FAMILY_MAP[label]] for label in contracts.LABELS], dtype=np.int64)


def _random_negative_supcon(
    embedding: torch.Tensor,
    labels: torch.Tensor,
    family_ids: torch.Tensor,
    *,
    temperature: float = 0.12,
    sample_weights: torch.Tensor,
) -> torch.Tensor:
    batch = embedding.shape[0]
    similarity = embedding @ embedding.T / temperature
    eye = torch.eye(batch, dtype=torch.bool, device=embedding.device)
    similarity = similarity.masked_fill(eye, -1e9)
    same_class = (labels[:, None] == labels[None, :]) & (~eye)
    negative_weights = (~eye).to(dtype=embedding.dtype)
    maximum = similarity.max(dim=1, keepdim=True).values.detach()
    exp_similarity = torch.exp(similarity - maximum) * negative_weights
    denominator = torch.log(exp_similarity.sum(dim=1, keepdim=True).clamp(min=1e-12)) + maximum
    log_probability = similarity - denominator
    positive_counts = same_class.sum(dim=1)
    valid = positive_counts > 0
    if not valid.any():
        return embedding.new_zeros(())
    per_row = -(log_probability * same_class.to(embedding.dtype)).sum(dim=1)[valid] / positive_counts[valid]
    return (per_row * sample_weights[valid]).mean()


def _to_tensors(atoms: Mapping[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: torch.as_tensor(value, device=device, dtype=torch.float32) for key, value in atoms.items()}


def _gate_report(model: MixerReadoutModel) -> tuple[dict[str, Any], dict[str, float], float]:
    report: dict[str, Any] = {}
    entropies: dict[str, float] = {}
    for backbone, gates in model.mixer.gates().items():
        values = gates.detach().cpu().numpy().astype(np.float64)
        labels = model.mixer.labels
        entropy = float(-np.sum(values * np.log(np.maximum(values, 1e-300))))
        entropies[backbone] = entropy
        report[backbone] = {
            "by_atom": {label: float(value) for label, value in zip(labels, values, strict=True)},
            "by_depth_pool_difference": {
                label: float(value) for label, value in zip(labels, values, strict=True)
            },
            "entropy": entropy,
            "kl_to_uniform": float(np.sum(values * np.log(np.maximum(values * len(values), 1e-300)))),
        }
    mean_entropy = float(np.mean(list(entropies.values()))) if entropies else 0.0
    return report, entropies, mean_entropy


def fit_predict_mixer_split(
    raw_by_backbone: Mapping[str, np.ndarray | Mapping[tuple[int, int], np.ndarray]],
    labels: Sequence[Any] | np.ndarray,
    prompt_keys: Sequence[Any] | np.ndarray,
    source_groups: Sequence[Any] | np.ndarray,
    *,
    official_train_indices: Sequence[int] | np.ndarray,
    p1_indices: Sequence[int] | np.ndarray,
    p2_indices: Sequence[int] | np.ndarray,
    validation_indices: Sequence[int] | np.ndarray,
    excluded_fold_indices: Sequence[int] | np.ndarray,
    row_pools: Sequence[Any],
    backbones: Sequence[str] | None = None,
    representation: str = "all_depths_diffs",
    gate_mode: str = "uniform",
    prep_seed: int = 20261207,
    head_seed: int = 20261207,
    mask_seed: int | None = None,
    epochs: int = 45,
    batch_size: int = 144,
    learning_rate: float = 0.0015,
    weight_decay: float = 0.02,
    atom_dropout: float = ATOM_DROPOUT,
    device: str | torch.device = "cpu",
    operator_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    artifact_dir: str | pathlib.Path | None = None,
    project_root: str | pathlib.Path = ".",
    contention_monitor: Any | None = None,
    stop_check: Callable[[], Any] | None = None,
    fold: int | None = None,
) -> dict[str, Any]:
    """Fit one R08 split and return validation logits plus fold diagnostics.

    The training loss includes Official train, P1, and P2. Carrier parameters
    use only Official train + P1. The caller owns a disjoint NumPy mask stream
    through ``mask_seed`` so matched arms can replay identical masks.
    """
    started = time.perf_counter()
    _check_contention(contention_monitor, force=True)
    _check_stop(stop_check)
    representation = _validate_representation(representation)
    if gate_mode not in GATE_MODES:
        raise ValueError(f"Unknown gate mode: {gate_mode!r}")
    if epochs < 1:
        raise ValueError("epochs must be positive")
    if batch_size != BATCH_SIZE or learning_rate != 0.0015 or weight_decay != 0.02:
        raise ValueError("R08 readout training is frozen at batch_size=144, lr=0.0015, wd=0.02")
    if float(atom_dropout) != ATOM_DROPOUT:
        raise ValueError(f"R08 atom dropout is frozen at {ATOM_DROPOUT}")
    names = tuple(backbones) if backbones is not None else tuple(
        name for name in contracts.BACKBONE_ORDER if name in raw_by_backbone
    )
    widths = width_allocation(names)
    first = raw_by_backbone[names[0]]
    first_blocks, n_rows = _extract_backbone_blocks(first, names[0], representation=representation)
    del first_blocks
    official, p1, p2, excluded, _ = _validate_fit_partition(
        official_train_indices=official_train_indices,
        p1_indices=p1_indices,
        p2_indices=p2_indices,
        excluded_fold_indices=excluded_fold_indices,
        row_pools=row_pools,
        n_rows=n_rows,
    )
    val = _indices(validation_indices, name="validation_indices", n_rows=n_rows)
    train_rows = np.concatenate((official, p1, p2))
    if set(train_rows) & set(val) or set(train_rows) & set(excluded):
        raise ValueError("Validation/excluded fold rows overlap mixer training rows")
    if len(val) == 0 or len(train_rows) < 32:
        raise ValueError("Mixer split requires non-empty validation and at least 32 training rows")
    pool_values = np.asarray(row_pools, dtype=object)
    if any(_row_role(pool_values[index]) == "p2" for index in np.concatenate((official, p1))):
        raise AssertionError("P2 entered the carrier fit partition")
    if any(_row_role(pool_values[index]) != "official" for index in val):
        raise ValueError("Validation indices must be rows from the Official pool")

    carrier = fit_mixer_carrier(
        raw_by_backbone,
        official,
        p1,
        p2_indices=p2,
        excluded_fold_indices=excluded,
        row_pools=row_pools,
        backbones=names,
        representation=representation,
        prep_seed=prep_seed,
    )
    train_atoms = transform_mixer_atoms(carrier, raw_by_backbone, train_rows)
    val_atoms = transform_mixer_atoms(carrier, raw_by_backbone, val)
    if sum(widths) != 1024 or any(value.shape[0] != len(train_rows) for value in train_atoms.values()):
        raise AssertionError("Mixer train atom dimensions do not match frozen budget")

    y_all = np.asarray(labels)
    prompt_values = np.asarray(prompt_keys, dtype=object)
    source_values = np.asarray(source_groups, dtype=object)
    if any(value.ndim != 1 or len(value) != n_rows for value in (y_all, prompt_values, source_values)):
        raise ValueError("labels, prompt_keys, and source_groups must align with the feature row order")
    y_train = _encode_labels(y_all, train_rows)
    y_val = _encode_labels(y_all, val)
    source_train = [str(value) for value in source_values[train_rows]]
    if np.issubdtype(y_all.dtype, np.integer):
        labels_for_weights = [contracts.LABELS[int(value)] for value in y_train]
    else:
        labels_for_weights = [str(value) for value in y_all[train_rows]]
    sample_weights = compute_d2_class_weights(labels_for_weights, source_train).astype(np.float32)
    if not np.isfinite(sample_weights).all() or np.any(sample_weights < 0) or sample_weights.mean() <= 0:
        raise AssertionError("D2 sample weight invariant failed")

    device_obj = torch.device(device)
    torch.manual_seed(int(head_seed))
    rng_batches = np.random.default_rng(int(head_seed))
    rng_masks = np.random.default_rng(int(head_seed if mask_seed is None else mask_seed))
    x_train = _to_tensors(train_atoms, device_obj)
    x_val = _to_tensors(val_atoms, device_obj)
    y_t = torch.as_tensor(y_train, device=device_obj, dtype=torch.long)
    sw_t = torch.as_tensor(sample_weights / sample_weights.mean(), device=device_obj, dtype=torch.float32)
    family_ids = torch.as_tensor(_class_family_indices()[y_train], device=device_obj, dtype=torch.long)
    mixer = LayerwiseStyleMixer(
        names,
        representation=representation,
        gate_mode=gate_mode,
        atom_dropout=atom_dropout,
    )
    model = MixerReadoutModel(mixer).to(device_obj)
    parameter_counts = model.parameter_counts
    if parameter_counts["readout"] != 623_826:
        raise AssertionError("Frozen R07 readout parameter count changed")
    expected_gate_count = 0 if gate_mode == "uniform" else len(names) * len(atom_labels(representation))
    if parameter_counts["gates"] != expected_gate_count:
        raise AssertionError("Gate scalar count invariant failed")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    n_train = len(train_rows)
    training_batch_count = 0
    mask_invariants_ok = True
    family_train = family_ids
    model.train()
    for epoch_index in range(epochs):
        _check_contention(contention_monitor, force=False)
        _check_stop(stop_check)
        permutation = rng_batches.permutation(n_train)
        batches = [permutation[start : start + batch_size] for start in range(0, n_train, batch_size)]
        batches = [batch for batch in batches if len(batch) >= 32]
        for batch_indices in batches:
            idx = torch.as_tensor(batch_indices, device=device_obj, dtype=torch.long)
            xb = {key: value[idx] for key, value in x_train.items()}
            yb = y_t[idx]
            wb = sw_t[idx]
            fb = family_train[idx]
            masks_np = sample_atom_masks(
                len(batch_indices), names, len(atom_labels(representation)), atom_dropout, rng_masks
            )
            mask_invariants_ok = mask_invariants_ok and all(
                mask.shape == (len(batch_indices), len(atom_labels(representation)))
                and np.all((mask == 0.0) | (mask == 1.0))
                and np.all(mask.sum(axis=1) > 0.0)
                for mask in masks_np.values()
            )
            masks = {key: torch.as_tensor(value, device=device_obj, dtype=torch.float32) for key, value in masks_np.items()}
            logits, embedding = model(xb, atom_masks=masks, operator_fn=operator_fn)
            ce = F.cross_entropy(logits, yb, reduction="none")
            loss_ce = (ce * wb).mean()
            loss_supcon = _random_negative_supcon(embedding, yb, fb, sample_weights=wb)
            loss = 0.65 * loss_ce + 0.35 * loss_supcon + GATE_KL_WEIGHT * model.mixer.gate_regularization()
            if not torch.isfinite(loss):
                raise FloatingPointError("Mixer training loss became non-finite")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            training_batch_count += 1
        scheduler.step()
        _check_contention(contention_monitor, force=False)
        _check_stop(stop_check)

    if training_batch_count == 0 or not mask_invariants_ok:
        raise AssertionError("Mixer training had no valid batches or violated an atom-mask invariant")

    model.eval()
    with torch.inference_mode():
        val_logits_t, _val_embedding, val_carrier_t = model(
            x_val, operator_fn=operator_fn, return_carrier=True
        )
        val_logits = val_logits_t.detach().cpu().numpy().astype(np.float32)
        val_probabilities = torch.softmax(val_logits_t, dim=-1).detach().cpu().numpy().astype(np.float64)
        val_carrier = val_carrier_t.detach().cpu().numpy().astype(np.float32)
    if val_logits.shape != (len(val), 18) or val_probabilities.shape != (len(val), 18):
        raise AssertionError("Mixer validation logits/probability shape invariant failed")
    if not np.isfinite(val_logits).all() or not np.isfinite(val_probabilities).all() or not np.isfinite(val_carrier).all():
        raise FloatingPointError("Mixer validation output contains NaN or Inf")
    if not np.allclose(val_probabilities.sum(axis=1), 1.0, atol=1e-6):
        raise AssertionError("Mixer probabilities do not sum to one")
    _check_contention(contention_monitor, force=True)
    _check_stop(stop_check)
    gates, per_backbone_entropy, mean_entropy = _gate_report(model)
    zero_rates = {name: max(train_atoms.zero_vector_rates[name], val_atoms.zero_vector_rates[name]) for name in names}
    report = {
        "fold": fold,
        "backbones": list(names),
        "widths": list(widths),
        "representation": representation,
        "gate_mode": gate_mode,
        "prep_seed": int(prep_seed),
        "head_seed": int(head_seed),
        "mask_seed": int(head_seed if mask_seed is None else mask_seed),
        "gates": gates,
        "gate_entropy": {"by_backbone": per_backbone_entropy, "mean": mean_entropy},
        "gate_kl_mean": float(model.mixer.gate_regularization().detach().cpu()),
        "zero_vector_rates": zero_rates,
        "atom_zero_vector_rates": {
            name: [max(a, b) for a, b in zip(train_atoms.atom_zero_vector_rates[name], val_atoms.atom_zero_vector_rates[name], strict=True)]
            for name in names
        },
        "parameter_counts": parameter_counts,
        "fit_row_counts": {
            "official_train": int(len(official)),
            "p1": int(len(p1)),
            "p2_in_loss_only": int(len(p2)),
            "carrier_official_plus_p1": int(len(carrier.fit_row_indices)),
            "validation": int(len(val)),
            "excluded_fold": int(len(excluded)),
        },
        "assertions": {
            "carrier_excludes_p2": not bool(set(carrier.fit_row_indices) & set(p2)),
            "carrier_excludes_heldout": not bool(set(carrier.fit_row_indices) & set(excluded)),
            "fixed_width_1024": val_carrier.shape == (len(val), 1024),
            "finite_logits_probabilities": bool(np.isfinite(val_logits).all() and np.isfinite(val_probabilities).all()),
            "probability_rows_sum_to_one": bool(np.allclose(val_probabilities.sum(axis=1), 1.0, atol=1e-6)),
            "atom_masks_binary_nonempty": bool(mask_invariants_ok),
            "effective_gate_rows_normalized": True,
        },
        "training_batch_count": training_batch_count,
        "elapsed_sec": float(time.perf_counter() - started),
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
    }
    result: dict[str, Any] = {
        "logits": val_logits,
        "probabilities": val_probabilities,
        "validation_indices": val.copy(),
        "validation_labels": y_val,
        "carrier": carrier,
        "atoms_train": train_atoms,
        "atoms_validation": val_atoms,
        "model": model,
        "fold_report": report,
    }
    if artifact_dir is not None:
        result["artifact_sha256"] = persist_mixer_split_artifacts(
            result, artifact_dir, project_root=project_root
        )
    return result


def _carrier_arrays(carrier: MixerCarrier) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    for backbone in carrier.backbones:
        fit = carrier.per_backbone[backbone]
        prefix = backbone.replace("-", "_")
        arrays[f"{prefix}_scaler_mean"] = np.asarray(fit.scaler.mean_, dtype=np.float64)
        arrays[f"{prefix}_scaler_scale"] = np.asarray(fit.scaler.scale_, dtype=np.float64)
        arrays[f"{prefix}_pca_mean"] = np.asarray(fit.pca.mean_, dtype=np.float64)
        arrays[f"{prefix}_pca_components"] = np.asarray(fit.pca.components_, dtype=np.float64)
        for (high, low, pool), scaler in fit.diff_scalers.items():
            key = f"{prefix}_diff_{high}_{low}_{pool}"
            arrays[f"{key}_mean"] = np.asarray(scaler.mean_, dtype=np.float64)
            arrays[f"{key}_scale"] = np.asarray(scaler.scale_, dtype=np.float64)
    return arrays


def persist_mixer_split_artifacts(
    result: Mapping[str, Any],
    artifact_dir: str | pathlib.Path,
    *,
    project_root: str | pathlib.Path = ".",
) -> dict[str, str]:
    """Persist split outputs as numeric NPZ, Parquet diagnostics, and JSON manifest."""
    carrier = result.get("carrier")
    model = result.get("model")
    if not isinstance(carrier, MixerCarrier) or not isinstance(model, MixerReadoutModel):
        raise ValueError("result must contain a fitted carrier and mixer readout")
    output_dir = _ensure_artifact_leaf(artifact_dir, project_root=project_root)
    stem = f"mixer_fold{result['fold_report'].get('fold') if result['fold_report'].get('fold') is not None else 'split'}"
    npz_path = output_dir / f"{stem}_fit.npz"
    parquet_path = output_dir / f"{stem}_diagnostics.parquet"
    json_path = output_dir / f"{stem}_manifest.json"
    contracts._validate_artifact_path(
        npz_path, "r08_fit_npz", project_root=project_root, require_exists=False
    )
    contracts._validate_artifact_path(
        parquet_path, "r08_oof_parquet", project_root=project_root, require_exists=False
    )
    contracts._validate_artifact_path(
        json_path, "r08_manifest_json", project_root=project_root, require_exists=False
    )
    arrays = _carrier_arrays(carrier)
    arrays.update(
        {
            "logits": np.asarray(result["logits"], dtype=np.float32),
            "probabilities": np.asarray(result["probabilities"], dtype=np.float64),
            "validation_indices": np.asarray(result["validation_indices"], dtype=np.int64),
            "validation_labels": np.asarray(result["validation_labels"], dtype=np.int64),
        }
    )
    for name, state in model.state_dict().items():
        arrays[f"model_{name.replace('.', '_')}"] = state.detach().cpu().numpy()
    train_atoms = result["atoms_train"]
    validation_atoms = result["atoms_validation"]
    for backbone in carrier.backbones:
        prefix = backbone.replace("-", "_")
        arrays[f"atoms_train_{prefix}"] = np.asarray(train_atoms[backbone], dtype=np.float32)
        arrays[f"atoms_validation_{prefix}"] = np.asarray(validation_atoms[backbone], dtype=np.float32)
    if model.mixer.gate_mode == "uniform":
        arrays["uniform_carrier_train"] = compose_uniform_carrier(train_atoms)
        arrays["uniform_carrier_validation"] = compose_uniform_carrier(validation_atoms)
    npz_sha = contracts.write_atomic_npz(npz_path, arrays, "r08_fit_npz", project_root=project_root)
    report = result["fold_report"]
    rows: list[dict[str, Any]] = []
    for backbone, details in report["gates"].items():
        for atom, value in details["by_atom"].items():
            rows.append(
                {
                    "fold": report.get("fold"),
                    "backbone": backbone,
                    "atom": atom,
                    "gate": value,
                    "entropy": details["entropy"],
                    "kl_to_uniform": details["kl_to_uniform"],
                    "zero_vector_rate": report["zero_vector_rates"][backbone],
                }
            )
    parquet_sha = contracts.write_atomic_parquet(
        parquet_path, pd.DataFrame(rows), "r08_oof_parquet", project_root=project_root
    )
    manifest = {
        "schema_version": "ntl_r08_mixer_fit_v1",
        "scope_tag": contracts.SCOPE_TAG,
        "submission_clearance": contracts.SUBMISSION_CLEARANCE,
        "artifact_names": {
            "fit_npz": npz_path.name,
            "diagnostics_parquet": parquet_path.name,
        },
        "sha256": {npz_path.name: npz_sha, parquet_path.name: parquet_sha},
        "fold_report": report,
        "representation": carrier.representation,
        "backbones": list(carrier.backbones),
        "widths": list(carrier.widths),
        "parameter_counts": model.parameter_counts,
    }
    json_sha = contracts.write_atomic_json(
        json_path, manifest, "r08_manifest_json", project_root=project_root
    )
    return {npz_path.name: npz_sha, parquet_path.name: parquet_sha, json_path.name: json_sha}


__all__ = [
    "ATOM_DROPOUT",
    "BackboneCarrier",
    "GATE_KL_WEIGHT",
    "GATE_MODES",
    "LayerwiseStyleMixer",
    "MixerFitStoppedError",
    "MixerAtomTransform",
    "MixerCarrier",
    "MixerReadoutModel",
    "READOUT_PARAMETER_COUNT",
    "REPRESENTATIONS",
    "atom_labels",
    "compose_uniform_carrier",
    "fit_mixer_carrier",
    "fit_predict_mixer_split",
    "persist_mixer_split_artifacts",
    "sample_atom_masks",
    "transform_mixer_atoms",
    "width_allocation",
]
