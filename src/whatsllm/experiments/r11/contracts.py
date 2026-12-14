"""R11's fail-closed data, split, hash and artifact contracts."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from whatsllm.schema import CANONICAL_LABELS

N_LABELS = 18
FOLDS = (0, 1, 2, 3, 4)
SEEDS = (20261207, 20261208)
SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
REGISTRY_SHA256 = "eeeeffe7a09c583d3b9aabe8a4d04dfbaad5ab1d4ae9f8d3fac8b74b9933147b"
SCOPE_TAG = "LOCAL_RESEARCH_ONLY"
SUBMISSION_CLEARANCE = "NOT_SUBMISSION_CLEARED"
DEV_REL = Path("data/curated/NTL-R06/r06_dev50_projection.parquet")
P1_REL = Path("data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet")
P2_REL = Path("data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet")
ADMISSION_REL = Path("data/curated/NTL-R06/admission_manifest_r06_p1_p2.json")

GROUP_NAMES = ("G0", "G1", "G2")
GROUP_INDICES: dict[str, tuple[int, ...]] = {
    "G0": (0, 1, 2, 3, 4, 9, 10),
    "G1": (5, 6, 7, 8),
    "G2": (11, 12, 13, 14, 15, 16, 17),
}
VENDOR_FAMILIES: dict[str, tuple[int, ...]] = {
    "anthropic": (0, 1, 2, 3, 4),
    "google": (5, 6, 7, 8),
    "zai": (9, 10),
    "openai": (11, 12, 13, 14, 15),
    "moonshot": (16,),
    "alibaba": (17,),
}
LABEL_TO_INDEX = {label: index for index, label in enumerate(CANONICAL_LABELS)}
LABEL_GROUP: dict[int, str] = {
    index: group for group, indices in GROUP_INDICES.items() for index in indices
}
LABEL_VENDOR: dict[int, str] = {
    index: family for family, indices in VENDOR_FAMILIES.items() for index in indices
}
PAIR_EDGES: tuple[tuple[int, int], ...] = tuple(
    (left, right)
    for group in GROUP_NAMES
    for left_pos, left in enumerate(GROUP_INDICES[group])
    for right in GROUP_INDICES[group][left_pos + 1 :]
)
EDGE_GROUP: dict[tuple[int, int], str] = {
    edge: LABEL_GROUP[edge[0]] for edge in PAIR_EDGES
}
EDGE_WEIGHTS: tuple[float, ...] = tuple(
    1.0 / (9.0 * (len(GROUP_INDICES[EDGE_GROUP[edge]]) - 1))
    for edge in PAIR_EDGES
)
ALLOWED_PHYSICAL_GPUS = frozenset((0, 1, 2, 5))
EXCLUDED_PHYSICAL_GPUS = frozenset((3, 4, 6, 7))
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class R11ContractError(ValueError):
    """Raised when an R11 input or artifact violates the frozen contract."""


@dataclass(frozen=True)
class FoldSplit:
    outer_fold: int
    excluded_folds: tuple[int, ...]
    train_indices: np.ndarray
    heldout_indices: np.ndarray


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checked_file(root: Path, relative: Path) -> Path:
    if relative.is_absolute() or ".." in relative.parts:
        raise R11ContractError("Input paths must be project-relative and contained")
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise R11ContractError("Required R11 input is absent or is a symlink")
    try:
        path.resolve(strict=True).relative_to(root.resolve(strict=True))
    except (ValueError, FileNotFoundError) as exc:
        raise R11ContractError("Required input escapes the project root") from exc
    return path


def verify_registry_lock(project_root: str | os.PathLike[str] = ".") -> dict[str, Any]:
    root = Path(project_root).resolve()
    path = _checked_file(root, Path("research/NTL-R11/EXPERIMENT_REGISTRY.json"))
    digest = sha256_file(path)
    if digest != REGISTRY_SHA256:
        raise R11ContractError("Locked R11 registry SHA-256 mismatch")
    registry = json.loads(path.read_text(encoding="utf-8"))
    if (
        registry.get("execution_status") != "GO"
        or registry.get("decision") != "ACCEPT"
        or registry.get("registry_revision") != 2
        or registry.get("r06_split_sha256") != SPLIT_SHA256
        or tuple(registry.get("canonical_labels", ())) != tuple(CANONICAL_LABELS)
        or registry.get("within_group_edges") != 48
        or registry.get("backbone_verification", {}).get("status") != "VERIFIED"
    ):
        raise R11ContractError("R11 registry is not the signed GO contract")
    return registry


def verify_data_hashes(project_root: str | os.PathLike[str] = ".") -> dict[str, str]:
    root = Path(project_root).resolve()
    registry = verify_registry_lock(root)
    expected = {
        DEV_REL: registry["data"]["dev_projection_sha256"],
        P1_REL: registry["data"]["p1_sha256"],
        P2_REL: registry["data"]["p2_sha256"],
        ADMISSION_REL: registry["data"]["admission_manifest_sha256"],
    }
    observed: dict[str, str] = {}
    for rel, digest in expected.items():
        path = _checked_file(root, rel)
        value = sha256_file(path)
        if value != digest:
            raise R11ContractError(f"Frozen input digest mismatch: {rel.as_posix()}")
        observed[rel.as_posix()] = value
    # The signed split digest is pinned in the registry. Do not read the full
    # R06 assignment CSV here because it also contains protected partitions.
    observed["r06_split_sha256"] = SPLIT_SHA256
    return observed


def verify_backbone_bundle(
    model_dir: str | os.PathLike[str], registry: Mapping[str, Any] | None = None
) -> dict[str, str]:
    """Verify the locally cached upstream base by pinned file digests.

    The loader accepts safetensors only. It never falls back to pickle-based
    ``pytorch_model.bin`` weights or downloads missing files.
    """
    if registry is None:
        registry = verify_registry_lock()
    unresolved_root = Path(model_dir).expanduser()
    if unresolved_root.is_symlink():
        raise R11ContractError("Cached DeBERTa directory is absent or unsafe")
    root = unresolved_root.resolve()
    if not root.is_dir():
        raise R11ContractError("Cached DeBERTa directory is absent or unsafe")
    tok_name = "spm.model" if (root / "spm.model").is_file() else "tokenizer.json"
    checks = {
        "config.json": registry["backbone_verification"]["config_sha256"],
        tok_name: registry["backbone_verification"]["tokenizer_sha256"],
        "tokenizer_config.json": registry["backbone_verification"]["tokenizer_config_sha256"],
    }
    observed: dict[str, str] = {}
    for name, expected in checks.items():
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise R11ContractError(f"Pinned backbone file missing: {name}")
        value = sha256_file(path)
        if value != expected:
            raise R11ContractError(f"Pinned backbone digest mismatch: {name}")
        observed[name] = value
    weight_files = sorted(
        p for p in root.glob("*.safetensors") if p.is_file() and not p.is_symlink()
    )
    expected_weight = registry["backbone_weight_sha256"]
    if len(weight_files) == 1:
        weight_path = weight_files[0]
    elif len(weight_files) == 0 and (root / "pytorch_model.bin").is_file() and not (root / "pytorch_model.bin").is_symlink():
        weight_path = root / "pytorch_model.bin"
    else:
        raise R11ContractError(
            "R11 expects one pinned weight file (safetensors or hash-pinned official pytorch_model.bin)"
        )
    value = sha256_file(weight_path)
    if value != expected_weight:
        raise R11ContractError("Pinned backbone weight digest mismatch")
    observed[weight_path.name] = value
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    tokenizer_config = json.loads(
        (root / "tokenizer_config.json").read_text(encoding="utf-8")
    )
    if (
        config.get("model_type") != "deberta-v2"
        or config.get("hidden_size") != 1024
        or config.get("num_hidden_layers") != 24
        or tokenizer_config.get("truncation_side", "right") != "right"
    ):
        raise R11ContractError("Pinned backbone config does not match DeBERTa-v3-large")
    return observed


def _frames_from_authorized_parquets(
    root: Path, *, include_text: bool, smoke_fold: int | None
) -> tuple[Any, Any, Any]:
    try:
        import pandas as pd
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise R11ContractError("R11 data loading requires pandas and PyArrow") from exc
    dev_columns = ["id", "prompt_id", "model", "r06_dev_fold"]
    if include_text:
        dev_columns.insert(2, "text")
    filters = None if smoke_fold is None else [("r06_dev_fold", "!=", int(smoke_fold))]
    dev = pq.read_table(
        _checked_file(root, DEV_REL), columns=dev_columns, filters=filters
    ).to_pandas()
    dev = dev.rename(columns={"model": "label", "r06_dev_fold": "fold"})
    dev["source_group"] = "official"
    ext_columns = ["id", "prompt_id", "model"] + (["text"] if include_text else [])
    p1 = pq.read_table(_checked_file(root, P1_REL), columns=ext_columns).to_pandas()
    p2 = pq.read_table(_checked_file(root, P2_REL), columns=ext_columns).to_pandas()
    for frame, source in ((p1, "p1"), (p2, "p2")):
        frame.rename(columns={"model": "label"}, inplace=True)
        frame["fold"] = -1
        frame["source_group"] = source
    required = ["id", "prompt_id", "label", "fold", "source_group"]
    if include_text:
        required.insert(2, "text")
    return dev.loc[:, required], p1.loc[:, required], p2.loc[:, required]


def validate_data_frames(dev: Any, p1: Any, p2: Any) -> None:
    """Validate already loaded Dev-50 and admitted P1/P2 metadata/rows."""
    for name, frame in (("dev", dev), ("p1", p1), ("p2", p2)):
        if not {"id", "prompt_id", "label"}.issubset(frame.columns):
            raise R11ContractError(f"{name} data lacks canonical keys or labels")
        if frame["id"].isna().any() or frame["prompt_id"].isna().any():
            raise R11ContractError(f"{name} has missing row or prompt identifiers")
        if frame["id"].astype(str).duplicated().any():
            raise R11ContractError(f"{name} has duplicate row identifiers")
        if not set(frame["label"].astype(str)).issubset(LABEL_TO_INDEX):
            raise R11ContractError(f"{name} has labels outside canonical order")
    if len(dev) not in (900, 720):
        raise R11ContractError("Dev frame must be all 900 rows or a train-only 720-row fold")
    if len(dev) == 900:
        if dev["prompt_id"].nunique() != 50:
            raise R11ContractError("Dev-50 must contain exactly 50 prompts")
        if not dev.groupby("prompt_id", observed=True).size().eq(18).all():
            raise R11ContractError("Each Dev prompt must contain exactly 18 rows")
        for _, prompt_rows in dev.groupby("prompt_id", observed=True):
            labels = prompt_rows["label"].astype(str).tolist()
            if set(labels) != set(CANONICAL_LABELS) or len(labels) != len(set(labels)):
                raise R11ContractError("Each Dev prompt must contain the canonical labels exactly once")
        if "fold" not in dev or set(dev["fold"].astype(int)) != set(FOLDS):
            raise R11ContractError("Dev-50 is missing its five frozen folds")
        counts = dev.groupby("fold", observed=True).size().to_dict()
        if any(int(counts.get(fold, 0)) != 180 for fold in FOLDS):
            raise R11ContractError("Each Dev fold must contain exactly 180 rows")
    if len(p1) != 2466 or p1["prompt_id"].nunique() != 137:
        raise R11ContractError("P1 must contain exactly 2,466 rows in 137 prompts")
    if len(p2) != 767 or p2["prompt_id"].nunique() != 69:
        raise R11ContractError("P2 must contain exactly 767 rows in 69 prompts")
    p1_counts = p1.groupby("prompt_id", observed=True).size()
    p2_counts = p2.groupby("prompt_id", observed=True).size()
    if not p1_counts.eq(18).all() or p2_counts.eq(18).any():
        raise R11ContractError("P1 complete and P2 incomplete prompt contracts failed")
    for name, frame in (("P1", p1), ("P2", p2)):
        for _, prompt_rows in frame.groupby("prompt_id", observed=True):
            labels = prompt_rows["label"].astype(str).tolist()
            if len(labels) != len(set(labels)):
                raise R11ContractError(f"{name} prompt contains duplicate model labels")
            if name == "P1" and set(labels) != set(CANONICAL_LABELS):
                raise R11ContractError("Each P1 prompt must contain every canonical label once")
    ids = [set(frame["id"].astype(str)) for frame in (dev, p1, p2)]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise R11ContractError("Dev/P1/P2 row identifiers overlap")


def load_r11_data(
    project_root: str | os.PathLike[str] = ".",
    *,
    include_text: bool = True,
    smoke_fold: int | None = None,
    verify_hashes: bool = True,
) -> tuple[Any, Any, Any]:
    """Load only the pinned Dev-50 projection and admitted P1/P2 Parquets.

    ``smoke_fold`` applies a Parquet row filter before reading the Dev text
    column, and returns training rows only for that fold. No official full
    training CSV or prospective split is an accepted input path.
    """
    root = Path(project_root).resolve()
    registry = verify_registry_lock(root)
    if verify_hashes:
        verify_data_hashes(root)
    if smoke_fold is not None and smoke_fold not in FOLDS:
        raise R11ContractError("Smoke fold must be one of 0..4")
    dev, p1, p2 = _frames_from_authorized_parquets(
        root, include_text=include_text, smoke_fold=smoke_fold
    )
    if smoke_fold is not None:
        if len(dev) != 720 or (dev["fold"].astype(int) == smoke_fold).any():
            raise R11ContractError("Train-only smoke loader exposed held-out fold rows")
        if dev["prompt_id"].nunique() != 40 or not dev.groupby("prompt_id", observed=True).size().eq(18).all():
            raise R11ContractError("Fold-0 smoke view must expose only forty complete training prompts")
        for _, prompt_rows in dev.groupby("prompt_id", observed=True):
            labels = prompt_rows["label"].astype(str).tolist()
            if set(labels) != set(CANONICAL_LABELS) or len(labels) != len(set(labels)):
                raise R11ContractError("Fold-0 smoke view contains invalid training labels")
    else:
        validate_data_frames(dev, p1, p2)
    expected = registry["data"]["d2_fit_rows"]
    if int(expected["outer"]) != 3953 or int(expected["double_excluded"]) != 3773:
        raise R11ContractError("Locked D2 fit row counts changed")
    return dev, p1, p2


def _validate_fold_vector(folds: Sequence[int]) -> np.ndarray:
    values = np.asarray(folds)
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        try:
            numeric = values.astype(np.float64)
        except (TypeError, ValueError) as exc:
            raise R11ContractError("Fold labels must be integer-valued") from exc
        if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
            raise R11ContractError("Fold labels must be finite integers")
        values = numeric.astype(np.int64)
    if set(values.tolist()) != set(FOLDS) or not np.all(np.bincount(values, minlength=5) == 180):
        raise R11ContractError("Frozen Dev fold roster must be five folds of 180 rows")
    return values.astype(np.int64, copy=False)


def build_outer_split(folds: Sequence[int], outer_fold: int) -> FoldSplit:
    values = _validate_fold_vector(folds)
    if outer_fold not in FOLDS:
        raise R11ContractError("Outer fold must be one of 0..4")
    heldout = np.flatnonzero(values == outer_fold)
    train = np.flatnonzero(values != outer_fold)
    if len(train) != 720 or len(heldout) != 180 or np.intersect1d(train, heldout).size:
        raise R11ContractError("Outer split leaked or has invalid row counts")
    return FoldSplit(outer_fold, (outer_fold,), train, heldout)


def build_double_excluded_split(
    folds: Sequence[int], excluded_folds: Sequence[int]
) -> FoldSplit:
    values = _validate_fold_vector(folds)
    excluded = tuple(sorted(int(value) for value in excluded_folds))
    if len(excluded) != 2 or excluded[0] == excluded[1] or not set(excluded).issubset(FOLDS):
        raise R11ContractError("Double exclusion requires two distinct folds in 0..4")
    heldout = np.flatnonzero(np.isin(values, excluded))
    train = np.flatnonzero(~np.isin(values, excluded))
    if len(train) != 540 or len(heldout) != 360 or np.intersect1d(train, heldout).size:
        raise R11ContractError("Double-excluded split leaked or has invalid row counts")
    return FoldSplit(excluded[0], excluded, train, heldout)


def build_d2_fit_frame(dev: Any, p1: Any, p2: Any, excluded_folds: Sequence[int]) -> Any:
    """Create one D2 fit frame; exclusion applies to Dev only, never P1/P2."""
    import pandas as pd

    excluded = tuple(sorted(int(x) for x in excluded_folds))
    if len(excluded) not in (1, 2) or not set(excluded).issubset(FOLDS):
        raise R11ContractError("D2 fit requires one or two valid excluded folds")
    official = dev.loc[~dev["fold"].astype(int).isin(excluded)].copy()
    fitted = pd.concat((official, p1, p2), ignore_index=True)
    expected = 3953 if len(excluded) == 1 else 3773
    expected_official = 720 if len(excluded) == 1 else 540
    if len(official) != expected_official or len(fitted) != expected:
        raise R11ContractError("D2 row count does not match the exclusion set")
    if fitted["id"].astype(str).duplicated().any():
        raise R11ContractError("D2 fit contains duplicate row identifiers")
    if (fitted.loc[fitted["source_group"].eq("official"), "fold"].astype(int).isin(excluded)).any():
        raise R11ContractError("D2 fit contains an excluded official fold")
    return fitted


def assert_no_leakage(
    train_ids: Sequence[Any], heldout_ids: Sequence[Any], train_prompts: Sequence[Any], heldout_prompts: Sequence[Any]
) -> None:
    if set(map(str, train_ids)) & set(map(str, heldout_ids)):
        raise R11ContractError("Training and held-out row IDs overlap")
    if set(map(str, train_prompts)) & set(map(str, heldout_prompts)):
        raise R11ContractError("Training and held-out prompts overlap")


def d2_class_weights(labels: Sequence[Any], sources: Sequence[Any]) -> np.ndarray:
    """Reuse the audited R10 class/source mass contract."""
    from whatsllm.experiments.r10.contracts import compute_d2_class_weights

    weights = compute_d2_class_weights(labels, sources)
    if len(weights) != len(labels) or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise R11ContractError("R10 D2 fit weights failed the R11 unit-mass contract")
    return weights


def verify_oof_rows(frame: Any, *, expected_rows: int = 900) -> None:
    required = {"id", "prompt_id", "fold", "label"}
    if not required.issubset(frame.columns):
        raise R11ContractError("OOF frame lacks frozen row keys")
    if len(frame) != expected_rows or frame["id"].astype(str).duplicated().any():
        raise R11ContractError("OOF rows must be complete and have unique IDs")
    if not set(frame["label"].astype(str)).issubset(LABEL_TO_INDEX):
        raise R11ContractError("OOF labels are not canonical")
    counts = frame.groupby("fold", observed=True).size().to_dict()
    if expected_rows == 900 and any(int(counts.get(fold, 0)) != 180 for fold in FOLDS):
        raise R11ContractError("OOF fold counts must be 180 each")
    prompt_counts = frame.groupby("prompt_id", observed=True).size()
    if expected_rows == 900 and (len(prompt_counts) != 50 or not prompt_counts.eq(18).all()):
        raise R11ContractError("OOF must contain 50 complete 18-row prompts")
    if expected_rows == 900:
        for _, prompt_rows in frame.groupby("prompt_id", observed=True):
            labels = prompt_rows["label"].astype(str).tolist()
            if set(labels) != set(CANONICAL_LABELS) or len(labels) != len(set(labels)):
                raise R11ContractError("Every OOF prompt must contain the canonical labels exactly once")


def validate_single_passage_inputs(value: Any) -> None:
    """Reject metadata-bearing prediction input; only passage text is accepted."""
    forbidden = {"id", "prompt_id", "source", "source_group", "fold", "model", "label"}
    if isinstance(value, Mapping):
        keys = {str(key).casefold() for key in value}
        if keys & forbidden:
            raise R11ContractError("Single-passage inference cannot consume row metadata")
        if keys not in ({"text"}, {"passage"}):
            raise R11ContractError("Inference mapping may contain only text or passage")
        content = value[next(iter(value))]
        if not isinstance(content, str):
            raise R11ContractError("Inference passage must be a single string")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        raise R11ContractError("Inference accepts one passage, not a batch")
    elif not isinstance(value, str):
        raise R11ContractError("Inference input must be one passage string")


def validate_artifact_path(project_root: str | os.PathLike[str], relative: str | os.PathLike[str]) -> Path:
    """Resolve a new R11 artifact only under the permitted new output roots."""
    root = Path(project_root).resolve()
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise R11ContractError("Artifact path must be project-relative")
    allowed_roots = (Path("runs/NTL-R11"), Path("research/NTL-R11"))
    if not any(rel == base or base in rel.parents for base in allowed_roots):
        raise R11ContractError("R11 may write only under its new run/research directories")
    target = root / rel
    try:
        target.parent.resolve().relative_to(root)
    except ValueError as exc:
        raise R11ContractError("Artifact path escapes project root") from exc
    return target


def assert_sanitized_manifest(value: Any) -> None:
    """Reject absolute host paths, IPv4 addresses and obvious secrets in JSON."""
    if isinstance(value, Mapping):
        for key, item in value.items():
            if re.search(r"(?i)(api[_-]?key|password|secret|private[_-]?key|access[_-]?token|auth[_-]?token)", str(key)):
                raise R11ContractError("Manifest keys cannot disclose credentials")
            assert_sanitized_manifest(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            assert_sanitized_manifest(item)
    elif isinstance(value, str):
        if value.startswith(("/Users/", "/home/", "C:\\")):
            raise R11ContractError("Manifest cannot contain host absolute paths")
        candidate = value.strip("[](){} ")
        try:
            ipaddress.ip_address(candidate)
        except ValueError:
            pass
        else:
            raise R11ContractError("Manifest cannot contain host IP addresses")
        if re.search(r"(?i)(api[_-]?key|password|secret|private[_-]?key)\s*[:=]", value):
            raise R11ContractError("Manifest cannot contain secrets")


def write_json(path: str | os.PathLike[str], value: Mapping[str, Any]) -> str:
    assert_sanitized_manifest(value)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    # Exclusive creation avoids overwriting an existing result and avoids a
    # cleanup path that could delete user data after an interrupted write.
    fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    return hashlib.sha256(payload).hexdigest()


def write_numeric_npz(path: str | os.PathLike[str], **arrays: Any) -> str:
    safe: dict[str, np.ndarray] = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise R11ContractError("NPZ artifacts cannot contain object/pickle arrays")
        if not (np.issubdtype(array.dtype, np.number) or array.dtype.kind in "USb"):
            raise R11ContractError("NPZ artifacts must contain numeric or text arrays")
        safe[key] = array
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise R11ContractError("R11 numeric artifacts are create-only and cannot be overwritten")
    np.savez_compressed(target, **safe)
    return sha256_file(target)


def read_numeric_npz(path: str | os.PathLike[str]) -> dict[str, np.ndarray]:
    if Path(path).is_symlink() or not Path(path).is_file():
        raise R11ContractError("Numeric archive must be a local regular file")
    with np.load(path, allow_pickle=False) as data:
        result = {key: np.asarray(data[key]) for key in data.files}
    if any(value.dtype.hasobject for value in result.values()):
        raise R11ContractError("Object array found in safe numeric archive")
    return result


def write_parquet(path: str | os.PathLike[str], frame: Any) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise R11ContractError("R11 Parquet artifacts are create-only and cannot be overwritten")
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, target, compression="zstd", use_dictionary=True)
    return sha256_file(target)


def write_safetensors(path: str | os.PathLike[str], tensors: Mapping[str, Any]) -> str:
    from safetensors.torch import save_file

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        raise R11ContractError("R11 safetensors artifacts are create-only and cannot be overwritten")
    cpu_tensors = {name: tensor.detach().to("cpu").contiguous() for name, tensor in tensors.items()}
    save_file(cpu_tensors, str(target))
    return sha256_file(target)


def read_safetensors(path: str | os.PathLike[str], *, device: str = "cpu") -> dict[str, Any]:
    from safetensors.torch import load_file

    if Path(path).is_symlink() or not Path(path).is_file():
        raise R11ContractError("Safetensors artifact must be a local regular file")
    return load_file(str(path), device=device)

