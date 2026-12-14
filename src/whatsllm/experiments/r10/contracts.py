"""NTL-R10 frozen design, replay, carrier, and compute contracts.

All artifact readers validate project-relative paths before opening or hashing.
The module has no import-time I/O and exposes a fit-only carrier interface:
held-out labels and features are not accepted by ``fit_shared_carrier``.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import os
import pathlib
import platform as platform_module
import re
import stat
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from whatsllm.schema import CANONICAL_LABELS as _SCHEMA_LABELS


SCOPE_TAG = "LOCAL_RESEARCH_ONLY"
SUBMISSION_CLEARANCE = "NOT_SUBMISSION_CLEARED"
R06_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
R06_DEV_PROJECTION_SHA256 = "9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f"
R06_ADMISSION_MANIFEST_SHA256 = "b694267a165dd04d09ff88556621f8929b879a5703ce2b8ec8eab5f57490a169"
R10_DESIGN_MEMO_SHA256 = "b7eaf5a46f6795d601d7637bfa88ab9b8244380f6a7e085f3e5d5e67c1259ce5"
R10_EXPERIMENT_REGISTRY_SHA256 = "c25e0466ae601baf1601985c4725c90f2e0dc656d55da894958c16e37d5a65f2"
R08_F3_DIAGNOSTICS_SHA256 = "a33ab97f825658b6dcec473091b3675ef74d6edcc971a219271aaf95c110c30b"
PRIMARY_OUTPUT = "R10-H02_cond"
PRIMARY_ALPHA = 0.5
PRIMARY_REFERENCE = "r08_Row10_B8"
R06_DEV_ROWS = 900
R06_DEV_PROMPTS = 50
R06_FOLDS = 5
P1_ROWS = 2466
P1_PROMPTS = 137
P2_ROWS = 767
P2_PROMPTS = 69
TOTAL_CACHE_ROWS = 4133
H04_SEED = 20261207
H04_PARTITION = (
    (8, 9, 6, 16, 1, 10, 13),
    (4, 11, 0, 7),
    (2, 15, 3, 12, 17, 14, 5),
)
H04_RANDOM_PARTITION = H04_PARTITION

CANONICAL_LABELS: tuple[str, ...] = tuple(_SCHEMA_LABELS)
if len(CANONICAL_LABELS) != 18 or len(set(CANONICAL_LABELS)) != 18:
    raise RuntimeError("The R10 design requires the frozen 18-label canonical axis")
LABEL_TO_INDEX: Mapping[str, int] = MappingProxyType(
    {label: index for index, label in enumerate(CANONICAL_LABELS)}
)

GROUP_INDICES: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "G0": (0, 1, 2, 3, 4, 9, 10),
        "G1": (5, 6, 7, 8),
        "G2": (11, 12, 13, 14, 15, 16, 17),
    }
)
GROUP_MAP: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        key: tuple(CANONICAL_LABELS[index] for index in indices)
        for key, indices in GROUP_INDICES.items()
    }
)
GROUP_PRIORS: tuple[float, ...] = (7 / 18, 4 / 18, 7 / 18)
NATURAL_GROUP_PRIORS: tuple[float, ...] = GROUP_PRIORS

FAMILY_INDICES: Mapping[str, tuple[int, ...]] = MappingProxyType(
    {
        "anthropic": (0, 1, 2, 3, 4),
        "google": (5, 6, 7, 8),
        "zai": (9, 10),
        "openai": (11, 12, 13, 14, 15),
        "moonshot": (16,),
        "alibaba": (17,),
    }
)
FAMILY_MAP: Mapping[str, str] = MappingProxyType(
    {
        CANONICAL_LABELS[index]: family
        for family, indices in FAMILY_INDICES.items()
        for index in indices
    }
)
FAMILY_PRIORS: Mapping[str, float] = MappingProxyType(
    {family: len(indices) / 18 for family, indices in FAMILY_INDICES.items()}
)
FAMILY_TO_GROUP: Mapping[str, str] = MappingProxyType(
    {
        "anthropic": "G0",
        "google": "G1",
        "zai": "G0",
        "openai": "G2",
        "moonshot": "G2",
        "alibaba": "G2",
    }
)
GROUP_FAMILY_UNION: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "G0": ("anthropic", "zai"),
        "G1": ("google",),
        "G2": ("openai", "moonshot", "alibaba"),
    }
)
SIX_FAMILY_INDICES: Mapping[str, tuple[int, ...]] = FAMILY_INDICES
SIX_FAMILY_PRIORS: Mapping[str, float] = FAMILY_PRIORS
DERIVED_FAMILY_PRIORS: Mapping[str, float] = FAMILY_PRIORS
GROUP_LABELS: Mapping[str, tuple[str, ...]] = GROUP_MAP
GROUP_MAPPING: Mapping[str, tuple[str, ...]] = GROUP_MAP
FAMILY_MAPPING: Mapping[str, str] = FAMILY_MAP
FAMILY_GROUP_UNION: Mapping[str, tuple[str, ...]] = GROUP_FAMILY_UNION

_group_roster = [index for indices in GROUP_INDICES.values() for index in indices]
_family_roster = [index for indices in FAMILY_INDICES.values() for index in indices]
if sorted(_group_roster) != list(range(18)) or len(set(_group_roster)) != 18:
    raise RuntimeError("R10 three-group mapping must be mutually exclusive and complete")
if sorted(_family_roster) != list(range(18)) or len(set(_family_roster)) != 18:
    raise RuntimeError("R10 six-family mapping must be mutually exclusive and complete")
if not np.isclose(sum(GROUP_PRIORS), 1.0) or not np.isclose(sum(FAMILY_PRIORS.values()), 1.0):
    raise RuntimeError("R10 natural group/family priors must sum to one")
for _group_name, _family_names in GROUP_FAMILY_UNION.items():
    _family_union = tuple(
        sorted(index for family in _family_names for index in FAMILY_INDICES[family])
    )
    if _family_union != tuple(sorted(GROUP_INDICES[_group_name])):
        raise RuntimeError("R10 six-family union does not match the three-group partition")

_partition_check = np.random.Generator(np.random.PCG64(H04_SEED)).permutation(18)
_partition_check = (
    tuple(int(x) for x in _partition_check[:7]),
    tuple(int(x) for x in _partition_check[7:11]),
    tuple(int(x) for x in _partition_check[11:]),
)
if _partition_check != H04_PARTITION:
    raise RuntimeError("The frozen H04 PCG64 partition disagrees with the registry")

PAIR_EDGES: tuple[tuple[int, int], ...] = tuple(
    (left, right)
    for indices in GROUP_INDICES.values()
    for offset, left in enumerate(indices)
    for right in indices[offset + 1 :]
)
WITHIN_GROUP_EDGES = PAIR_EDGES
if len(PAIR_EDGES) != 48 or tuple(
    sum(left in indices and right in indices for left, right in PAIR_EDGES)
    for indices in GROUP_INDICES.values()
) != (21, 6, 21):
    raise RuntimeError("The frozen R10 pair edge roster is invalid")

BACKBONE_ORDER: tuple[str, ...] = (
    "modernbert-large",
    "deberta-v3-large",
    "qwen3-8b-base",
    "qwen3-14b-base",
)
BACKBONE_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {
        "modernbert-large": MappingProxyType(
            {"shape": (4133, 9216), "hidden": 1024, "layers": (14, 21, 28), "pools": ("mean", "std", "cls"), "sha256": "0ba22191d2daf86dac5d848bc138df3bfffd4df6e1715916feca76baeb803c2d"}
        ),
        "deberta-v3-large": MappingProxyType(
            {"shape": (4133, 9216), "hidden": 1024, "layers": (12, 18, 24), "pools": ("mean", "std", "cls"), "sha256": "3fba88dad1a11754ce095e901a27831123ddb71a5f08f3cfc9eb343d881aa373"}
        ),
        "qwen3-8b-base": MappingProxyType(
            {"shape": (4133, 36864), "hidden": 4096, "layers": (18, 27, 36), "pools": ("mean", "std", "last"), "sha256": "d22890c90a3f1f351f3e03af68b6a2b4db1b69e29b394a658653d948c244acce"}
        ),
        "qwen3-14b-base": MappingProxyType(
            {"shape": (4133, 46080), "hidden": 5120, "layers": (20, 30, 40), "pools": ("mean", "std", "last"), "sha256": "c7bfc90d9a97285207656ae07eab1bb65d00b0a7b914d16b9b5730473a9ea174"}
        ),
    }
)

_ROLE_ROOTS: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "r10_freeze": ("research/NTL-R10",),
        "split_csv": ("research/NTL-R06/artifacts",),
        "r06_projection": ("data/curated/NTL-R06",),
        "admission_json": ("data/curated/NTL-R06",),
        "curated_parquet": ("data/curated/NTL-R05B-DATA01",),
        "frozen_cache": ("runs/NTL-R07/frozen_embeddings_v2",),
        "archived_r06": ("runs/NTL-R06", "runs/NTL-R06A"),
        "archived_r07": ("runs/NTL-R07",),
        "archived_r08": ("runs/NTL-R08",),
        "archive_research": ("research/NTL-R06A/artifacts", "research/NTL-R07", "research/NTL-R08"),
        "r10_output": ("runs/NTL-R10", "research/NTL-R10"),
    }
)
_ROLE_SUFFIXES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "r10_freeze": (".md", ".json"),
        "split_csv": (".csv",),
        "r06_projection": (".parquet",),
        "admission_json": (".json",),
        "curated_parquet": (".parquet",),
        "frozen_cache": (".npy", ".parquet"),
        "archived_r06": (".parquet", ".json"),
        "archived_r07": (".parquet", ".json"),
        "archived_r08": (".parquet", ".json"),
        "archive_research": (".json", ".md"),
        "r10_output": (".json", ".npz", ".parquet", ".csv"),
    }
)
_FORBIDDEN_COMPONENTS = frozenset({"lockbox", "holdout", "quarantine", "925-quarantine", "train.csv"})
_HOME_FRAGMENT_RE = re.compile(r"(?:^|[/\\])(?:Users|home)[/\\]", re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_PHYSICAL_GPUS = frozenset((0, 1, 2, 4, 5))
_PREFERRED_PHYSICAL_GPUS = (0, 1, 2)
_PERMANENT_GPU_EXCLUSIONS = frozenset((3, 6, 7))
_ACTIVE_THREADPOOL_LIMITER: Any = None


def _project_root(project_root: str | os.PathLike[str]) -> pathlib.Path:
    try:
        root = pathlib.Path(project_root).expanduser().resolve(strict=True)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("Project root does not exist") from exc
    if not root.is_dir():
        raise ValueError("Project root is not a directory")
    return root


def _raw_posix(value: str | os.PathLike[str]) -> str:
    try:
        raw = os.fspath(value)
    except TypeError as exc:
        raise ValueError("Invalid artifact path") from exc
    if not isinstance(raw, str) or "\\" in raw or "\x00" in raw:
        raise ValueError("Artifact paths must be NUL-free POSIX paths")
    return raw


def _under(relative: pathlib.PurePosixPath, root: str) -> bool:
    parts = pathlib.PurePosixPath(root).parts
    return len(relative.parts) >= len(parts) and relative.parts[: len(parts)] == parts


def validate_artifact_path(
    path: str | os.PathLike[str],
    *,
    project_root: str | os.PathLike[str] = ".",
    role: str | None = None,
    must_exist: bool = True,
    for_write: bool = False,
) -> pathlib.Path:
    """Validate role, scope, traversal, forbidden names, and symlinks before I/O."""
    raw = _raw_posix(path)
    pure = pathlib.PurePosixPath(raw)
    if not raw or pure.is_absolute() or any(part in {"", ".", ".."} for part in raw.split("/")):
        raise ValueError("Artifact path must be project-relative without traversal")
    components = tuple(part.casefold() for part in pure.parts)
    if any(
        part in _FORBIDDEN_COMPONENTS
        or "holdout" in part
        or "lockbox" in part
        or "quarantine" in part
        or part == "train.csv"
        for part in components
    ):
        raise PermissionError("Protected data path is forbidden")
    if any("925" in part and "quarantine" in part for part in components):
        raise PermissionError("Protected quarantine path is forbidden")
    if role is None:
        if for_write:
            role = "r10_output"
        else:
            matches = [
                (len(pathlib.PurePosixPath(root_name).parts), candidate_role)
                for candidate_role, roots in _ROLE_ROOTS.items()
                for root_name in roots
                if _under(pure, root_name) and pure.suffix.casefold() in _ROLE_SUFFIXES[candidate_role]
            ]
            if not matches:
                raise ValueError("Artifact path has no allowlisted R10 input role")
            role = max(matches)[1]
    if role is not None:
        if role not in _ROLE_ROOTS:
            raise ValueError("Unknown artifact role")
        if not any(_under(pure, root_name) for root_name in _ROLE_ROOTS[role]):
            raise ValueError("Artifact path is outside its allowlisted role root")
        if pure.suffix.casefold() not in _ROLE_SUFFIXES[role]:
            raise ValueError("Artifact suffix is not allowed for this role")
    root = _project_root(project_root)
    candidate = root.joinpath(*pure.parts)
    try:
        rel = candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Artifact path is outside the project") from exc
    cursor = root
    for position, component in enumerate(rel.parts):
        cursor = cursor / component
        final = position == len(rel.parts) - 1
        try:
            metadata = os.lstat(cursor)
        except FileNotFoundError:
            if not must_exist and final:
                return candidate
            raise ValueError("Artifact path does not exist")
        except OSError as exc:
            raise ValueError("Could not inspect artifact path") from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise ValueError("Symlinks are forbidden in artifact paths")
        if final:
            if for_write:
                if stat.S_ISDIR(metadata.st_mode):
                    raise ValueError("Output target is a directory")
                if not stat.S_ISREG(metadata.st_mode):
                    raise ValueError("Output target is not a regular file")
                raise FileExistsError("Immutable output already exists")
            if not stat.S_ISREG(metadata.st_mode):
                raise ValueError("Artifact is not a regular file")
        elif not stat.S_ISDIR(metadata.st_mode):
            raise ValueError("Artifact parent is not a directory")
    return candidate


def to_project_relative_posix(
    path: str | os.PathLike[str], *, project_root: str | os.PathLike[str] = "."
) -> str:
    """Return a safe project-relative POSIX path suitable for serialization."""
    raw = _raw_posix(path)
    root = _project_root(project_root)
    candidate = pathlib.Path(raw).expanduser()
    if candidate.is_absolute():
        absolute = pathlib.Path(os.path.abspath(os.fspath(candidate)))
        try:
            relative = absolute.relative_to(pathlib.Path(os.path.abspath(os.fspath(root))))
        except ValueError as exc:
            raise ValueError("Serialized paths must stay inside the project") from exc
    else:
        pure = pathlib.PurePosixPath(raw)
        if any(part in {"", ".", ".."} for part in raw.split("/")):
            raise ValueError("Serialized paths cannot contain traversal")
        relative = pathlib.Path(*pure.parts)
    result = relative.as_posix()
    if not result or result.startswith("/") or _HOME_FRAGMENT_RE.search(result):
        raise ValueError("Serialized path is not project-relative")
    return result


def _sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_validated_bytes(
    path: str | os.PathLike[str],
    *,
    project_root: str | os.PathLike[str] = ".",
    role: str,
    expected_sha256: str | None = None,
) -> tuple[bytes, str]:
    """Read bytes only after path validation, then optionally check the digest."""
    validated = validate_artifact_path(path, project_root=project_root, role=role)
    digest = _sha256_file(validated)
    if expected_sha256 is not None:
        expected = str(expected_sha256).lower()
        if not _SHA256_RE.fullmatch(expected) or digest != expected:
            raise ValueError("Artifact SHA-256 mismatch")
    with validated.open("rb") as handle:
        payload = handle.read()
    return payload, digest


def load_validated_json(
    path: str | os.PathLike[str],
    *,
    project_root: str | os.PathLike[str] = ".",
    role: str,
    expected_sha256: str | None = None,
) -> Any:
    payload, _ = load_validated_bytes(
        path,
        project_root=project_root,
        role=role,
        expected_sha256=expected_sha256,
    )
    try:
        return json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Invalid UTF-8 JSON artifact") from exc


def load_validated_npy(
    path: str | os.PathLike[str],
    *,
    project_root: str | os.PathLike[str] = ".",
    role: str = "frozen_cache",
    expected_sha256: str | None = None,
) -> np.ndarray:
    """Load one numeric NPY only after pre-open path and digest validation."""
    payload, _digest = load_validated_bytes(
        path, project_root=project_root, role=role, expected_sha256=expected_sha256
    )
    try:
        values = np.load(io.BytesIO(payload), allow_pickle=False)
    except Exception as exc:
        raise ValueError("Invalid non-executable NPY artifact") from exc
    if values.dtype.hasobject or not np.issubdtype(values.dtype, np.number):
        raise ValueError("NPY artifact must contain numeric values")
    return values


def load_validated_npz(
    path: str | os.PathLike[str],
    *,
    project_root: str | os.PathLike[str] = ".",
    role: str = "r10_output",
    expected_sha256: str | None = None,
) -> dict[str, np.ndarray]:
    """Load an NPZ with NumPy's non-executable mode and object-array rejection."""
    payload, _digest = load_validated_bytes(
        path, project_root=project_root, role=role, expected_sha256=expected_sha256
    )
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as bundle:
            values = {name: np.asarray(bundle[name]) for name in bundle.files}
    except Exception as exc:
        raise ValueError("Invalid non-executable NPZ artifact") from exc
    for name, value in values.items():
        if value.dtype.hasobject:
            raise ValueError(f"NPZ field {name} contains an object array")
    return values


def _registry_output_count(registry: Mapping[str, Any]) -> int:
    configs = registry.get("frozen_base_configs")
    if not isinstance(configs, list):
        raise ValueError("Frozen registry has no base-config list")
    count = 0
    for config in configs:
        count += len(config.get("outputs", []))
        count += len(config.get("derived_budget_only", []))
    return count


def verify_r10_freeze(
    project_root: str | os.PathLike[str] = ".",
) -> dict[str, Any]:
    """Prevalidate, hash, and structurally verify both frozen R10 design files."""
    root = _project_root(project_root)
    memo_path = validate_artifact_path(
        "research/NTL-R10/R10_DESIGN_MEMO.md", project_root=root, role="r10_freeze"
    )
    registry_path = validate_artifact_path(
        "research/NTL-R10/EXPERIMENT_REGISTRY.json", project_root=root, role="r10_freeze"
    )
    memo_digest = _sha256_file(memo_path)
    registry_digest = _sha256_file(registry_path)
    if memo_digest != R10_DESIGN_MEMO_SHA256:
        raise ValueError("R10 design memo SHA-256 mismatch")
    if registry_digest != R10_EXPERIMENT_REGISTRY_SHA256:
        raise ValueError("R10 registry SHA-256 mismatch")
    with registry_path.open("rb") as handle:
        registry = json.loads(handle.read().decode("utf-8"))
    if not isinstance(registry, Mapping):
        raise ValueError("R10 registry root must be a JSON object")
    if registry.get("scope_tag") != SCOPE_TAG or registry.get("submission_clearance") != SUBMISSION_CLEARANCE:
        raise ValueError("R10 registry scope stamp mismatch")
    if registry.get("design_memo_sha256") != memo_digest:
        raise ValueError("R10 registry memo pin mismatch")
    if int(registry.get("frozen_base_config_count", -1)) != 18:
        raise ValueError("R10 registry must contain 18 frozen base configurations")
    if len(registry.get("frozen_base_configs", [])) != 18 or _registry_output_count(registry) != 32:
        raise ValueError("R10 registry output roster must contain 32 outputs")
    primary = registry.get("primary_contrast", {})
    if (
        primary.get("id") != PRIMARY_OUTPUT
        or primary.get("reference") != PRIMARY_REFERENCE
        or float(primary.get("alpha", -1)) != PRIMARY_ALPHA
    ):
        raise ValueError("R10 primary contrast does not match the frozen design")
    if tuple(registry.get("canonical_labels", ())) != CANONICAL_LABELS:
        raise ValueError("R10 canonical labels do not match the package schema")
    groups = registry.get("groups", {})
    for name, labels in GROUP_MAP.items():
        if tuple(groups.get(name, ())) != labels:
            raise ValueError("R10 group mapping does not match the frozen design")
    family_indices = registry.get("family_indices", {})
    if {key: tuple(value) for key, value in family_indices.items()} != dict(FAMILY_INDICES):
        raise ValueError("R10 six-family mapping does not match the frozen design")
    split = registry.get("split_contract", {})
    frozen_counts = {
        "classes": 18,
        "dev_rows": 900,
        "dev_prompts": 50,
        "folds": 5,
        "outer_train_official": 720,
        "inner_train_official": 540,
        "p1_rows": P1_ROWS,
        "p1_prompts": P1_PROMPTS,
        "p2_rows": P2_ROWS,
        "p2_prompts": P2_PROMPTS,
        "total_cached_rows": TOTAL_CACHE_ROWS,
    }
    if split.get("r06_split_sha256") != R06_SPLIT_SHA256 or any(
        int(split.get(key, -1)) != value for key, value in frozen_counts.items()
    ):
        raise ValueError("R10 split and admission constants disagree with the frozen design")
    if split.get("d2", {}).get("source_ratio") != [2, 1] or split.get("d2", {}).get("class_mass") != "1/18":
        raise ValueError("R10 D2 source/class mass contract mismatch")
    if tuple(tuple(int(x) for x in group) for group in registry.get("group_indices", ())) != tuple(GROUP_INDICES.values()):
        raise ValueError("R10 group indices do not match the frozen design")
    if tuple(tuple(int(x) for x in edge) for edge in registry.get("pair_contract", {}).get("edges", ())) != PAIR_EDGES:
        raise ValueError("R10 oriented pair roster does not match the frozen design")
    h04 = next(
        (item for item in registry["frozen_base_configs"] if item.get("config_id") == "R10-H04"),
        None,
    )
    if h04 is None or tuple(tuple(int(x) for x in group) for group in h04.get("partition", ())) != H04_PARTITION:
        raise ValueError("R10 H04 PCG64 partition does not match the frozen design")
    expected_anchor_hits = {"ref_7g": 371, "ref_B8": 384, "ref_C9": 406, "r08_Row10_B8": 411, "r08_Row06_B8": 405}
    anchor_aliases = {"ref_7g": "ref_7g", "ref_B8": "ref_B8", "ref_C9": "ref_C9", "r08_Row10_B8": "r08_Row10_B8", "r08_Row06_B8": "r08_Row06_B8"}
    anchors = registry.get("archived_anchors", {})
    for name, expected_hits in expected_anchor_hits.items():
        record = anchors.get(anchor_aliases[name], {})
        if int(record.get("hits", -1)) != expected_hits:
            raise ValueError("R10 historical anchor pin mismatch")
    if not np.isclose(float(anchors["ref_C9"].get("ll", np.nan)), 1.6987145069241831, atol=1e-12, rtol=0.0):
        raise ValueError("R10 C9 historical log-loss pin mismatch")
    if not np.isclose(float(anchors["r08_Row10_B8"].get("ll", np.nan)), 1.6304149365639862, atol=1e-12, rtol=0.0):
        raise ValueError("R10 Row10+B8 historical log-loss pin mismatch")
    cache = registry.get("cache", {})
    if int(cache.get("row_index_rows", -1)) != TOTAL_CACHE_ROWS:
        raise ValueError("R10 cache row count pin mismatch")
    for name, spec in BACKBONE_SPECS.items():
        record = cache.get("backbones", {}).get(name, {})
        if tuple(record.get("shape", ())) != tuple(spec["shape"]) or record.get("dtype") != "float32" or record.get("sha256") != spec["sha256"]:
            raise ValueError("R10 frozen cache shape, dtype, or digest mismatch")
    return {
        "memo_sha256": memo_digest,
        "registry_sha256": registry_digest,
        "base_config_count": 18,
        "output_count": 32,
        "primary_output": PRIMARY_OUTPUT,
        "primary_alpha": PRIMARY_ALPHA,
        "registry": registry,
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
    }


def compute_d2_class_weights(
    labels: Sequence[Any], source_groups: Sequence[Any]
) -> np.ndarray:
    """Return unit-sum per-fit weights with equal class mass and 2:1 source mass."""
    labels_array = np.asarray(labels, dtype=object)
    sources_array = np.asarray(source_groups, dtype=object)
    if labels_array.ndim != 1 or sources_array.ndim != 1 or len(labels_array) != len(sources_array):
        raise ValueError("D2 labels and source groups must be aligned vectors")
    normalized_sources = np.asarray(
        [
            "official"
            if str(value).casefold() == "official"
            else "external"
            if str(value).casefold() in {"p1", "p2", "external", "combined_external"}
            else str(value).casefold()
            for value in sources_array
        ],
        dtype=object,
    )
    if not set(normalized_sources).issubset({"official", "external"}):
        raise ValueError("D2 source group is outside the admitted population")
    label_strings = np.asarray([str(value) for value in labels_array], dtype=object)
    if not set(label_strings).issubset(set(CANONICAL_LABELS)):
        raise ValueError("D2 labels are outside the frozen 18-label roster")
    weights = np.zeros(len(labels_array), dtype=np.float64)
    for label in CANONICAL_LABELS:
        class_rows = label_strings == label
        official_rows = class_rows & (normalized_sources == "official")
        external_rows = class_rows & ~official_rows
        n_official = int(official_rows.sum())
        n_external = int(external_rows.sum())
        if n_official == 0 and n_external == 0:
            raise ValueError("Every D2 fit must contain all 18 classes")
        if n_official and n_external:
            weights[official_rows] = (2.0 / 3.0 / 18.0) / n_official
            weights[external_rows] = (1.0 / 3.0 / 18.0) / n_external
        elif n_official:
            weights[official_rows] = (1.0 / 18.0) / n_official
        else:
            weights[external_rows] = (1.0 / 18.0) / n_external
    if not np.isfinite(weights).all() or not np.isclose(weights.sum(), 1.0, atol=1e-12, rtol=0.0):
        raise FloatingPointError("D2 class weights failed their unit-sum invariant")
    weights.setflags(write=False)
    return weights


def verify_split_and_admission_r10(
    project_root: str | os.PathLike[str] = ".",
) -> dict[str, pd.DataFrame]:
    """Reuse the read-only R09 split/admission verifier with R10 count checks."""
    from whatsllm.experiments.r09 import contracts as r09

    root = _project_root(project_root)
    frames = r09.verify_split_and_admission_r09(root)
    expected_rows = {"dev": 900, "p1": P1_ROWS, "p2": P2_ROWS}
    expected_prompts = {"dev": 50, "p1": P1_PROMPTS, "p2": P2_PROMPTS}
    for name, frame in frames.items():
        if len(frame) != expected_rows[name] or frame["prompt_id"].nunique() != expected_prompts[name]:
            raise ValueError("R10 verified split or admission count mismatch")
    if len(frames["dev"]["fold"].unique()) != 5 or not frames["dev"]["fold"].value_counts().sort_index().eq(180).all():
        raise ValueError("R10 frozen Dev fold roster mismatch")
    if frames["p2"]["prompt_id"].value_counts().eq(18).all():
        raise ValueError("R10 P2 must remain an incomplete prompt pool")
    if not frames["p1"]["prompt_id"].value_counts().eq(18).all() or frames["p2"]["prompt_id"].value_counts().eq(18).any():
        raise ValueError("R10 P1/P2 complete and incomplete prompt contracts are invalid")
    return frames


def d2_fit_weights(
    labels: Sequence[Any], source_groups: Sequence[Any]
) -> np.ndarray:
    """Alias naming the D2 weights used by supervised fit callbacks."""
    return compute_d2_class_weights(labels, source_groups)


def aggregate_probabilities(
    probabilities: np.ndarray, groups: Mapping[str, Sequence[int]] = GROUP_INDICES
) -> np.ndarray:
    """Sum canonical class probabilities into the specified disjoint taxonomy."""
    values = np.asarray(probabilities)
    if values.ndim < 1 or values.shape[-1] != len(CANONICAL_LABELS):
        raise ValueError("Probability array must end in the 18-class canonical axis")
    result = np.stack(
        [values[..., np.asarray(indices, dtype=np.int64)].sum(axis=-1) for indices in groups.values()],
        axis=-1,
    )
    return result


def conditional_mass_blend(
    anchor: np.ndarray,
    private: np.ndarray,
    groups: Mapping[str, Sequence[int]] = GROUP_INDICES,
    *,
    alpha: float = PRIMARY_ALPHA,
) -> np.ndarray:
    """Blend within-group conditionals while retaining each anchor group mass."""
    p0 = np.asarray(anchor, dtype=np.float64)
    p1 = np.asarray(private, dtype=np.float64)
    if p0.shape != p1.shape or p0.ndim != 2 or p0.shape[1] != 18:
        raise ValueError("Anchor and private probabilities must have matching (N, 18) shapes")
    if not 0.0 <= float(alpha) <= 1.0 or not np.isfinite(p0).all() or not np.isfinite(p1).all():
        raise ValueError("Conditional blend inputs or alpha are invalid")
    if (p0 < 0).any() or (p1 < 0).any():
        raise ValueError("Conditional blend probabilities must be nonnegative")
    seen = [index for indices in groups.values() for index in indices]
    if sorted(seen) != list(range(18)):
        raise ValueError("Conditional blend groups must partition the canonical labels")
    output = np.zeros_like(p0)
    for indices in groups.values():
        ix = np.asarray(indices, dtype=np.int64)
        mass = p0[:, ix].sum(axis=1, keepdims=True)
        anchor_cond = np.divide(p0[:, ix], mass, out=np.zeros_like(p0[:, ix]), where=mass > 0)
        private_mass = p1[:, ix].sum(axis=1, keepdims=True)
        private_cond = np.divide(p1[:, ix], private_mass, out=np.zeros_like(p1[:, ix]), where=private_mass > 0)
        if len(ix) == 1:
            blended = np.ones_like(anchor_cond)
        else:
            logits = (1.0 - float(alpha)) * np.log(np.maximum(anchor_cond, 1e-300))
            logits += float(alpha) * np.log(np.maximum(private_cond, 1e-300))
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            blended = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        output[:, ix] = mass * blended
    return output


def verify_group_family_relation(
    probabilities: np.ndarray, *, atol: float = 1e-12
) -> dict[str, np.ndarray]:
    """Return both main-group and six-family masses and assert their union identity."""
    group_mass = aggregate_probabilities(probabilities, GROUP_INDICES)
    family_mass = aggregate_probabilities(probabilities, FAMILY_INDICES)
    family_order = tuple(FAMILY_INDICES)
    group_order = tuple(GROUP_INDICES)
    family_pos = {name: position for position, name in enumerate(family_order)}
    expected = np.stack(
        [
            sum(family_mass[..., family_pos[name]] for name in GROUP_FAMILY_UNION[group])
            for group in group_order
        ],
        axis=-1,
    )
    if not np.allclose(group_mass, expected, atol=atol, rtol=0.0):
        raise AssertionError("Six-family masses do not union to the three R10 groups")
    return {"group_mass": group_mass, "family_mass": family_mass}


def _frozen_array(values: np.ndarray, *, dtype: Any = np.float64) -> np.ndarray:
    result = np.ascontiguousarray(np.asarray(values, dtype=dtype)).copy()
    result.setflags(write=False)
    return result


@dataclass(frozen=True)
class BackboneCarrierState:
    name: str
    width: int
    block_keys: tuple[tuple[int, int], ...]
    block_starts: tuple[int, ...]
    block_stops: tuple[int, ...]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    pca_mean: np.ndarray
    pca_components: np.ndarray
    diff_keys: tuple[tuple[int, int, int], ...]
    diff_means: tuple[np.ndarray, ...]
    diff_scales: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class CarrierState:
    """Immutable fit parameters for the 296-D single-passage R10 carrier."""

    backbones: tuple[str, ...]
    per_backbone: Mapping[str, BackboneCarrierState]
    nap_mu: np.ndarray
    nap_A: np.ndarray
    final_mean: np.ndarray
    final_components: np.ndarray
    final_rms: float
    prep_seed: int
    scope: str
    exclusion_folds: tuple[int, ...]
    fit_id_sha256: str
    fit_prompt_sha256: str
    carrier_sha256: str
    scope_tag: str = SCOPE_TAG
    submission_clearance: str = SUBMISSION_CLEARANCE

    def transform(
        self, x_any: Mapping[str, np.ndarray], *, dtype: Any = np.float64
    ) -> np.ndarray:
        return transform_carrier(self, x_any, dtype=dtype)


def _carrier_parameter_arrays(state: CarrierState) -> Mapping[str, np.ndarray]:
    result: dict[str, np.ndarray] = {
        "nap_mu": state.nap_mu,
        "nap_A": state.nap_A,
        "final_mean": state.final_mean,
        "final_components": state.final_components,
    }
    for name in state.backbones:
        item = state.per_backbone[name]
        prefix = f"{name}/"
        result[prefix + "scaler_mean"] = item.scaler_mean
        result[prefix + "scaler_scale"] = item.scaler_scale
        result[prefix + "pca_mean"] = item.pca_mean
        result[prefix + "pca_components"] = item.pca_components
        for index, (mean, scale) in enumerate(zip(item.diff_means, item.diff_scales, strict=True)):
            result[prefix + f"diff_{index}_mean"] = mean
            result[prefix + f"diff_{index}_scale"] = scale
    return MappingProxyType(result)


def _carrier_digest(
    parameters: Mapping[str, np.ndarray],
    *,
    prep_seed: int,
    scope: str,
    exclusion_folds: Sequence[int],
    fit_id_sha256: str,
    fit_prompt_sha256: str,
) -> str:
    digest = hashlib.sha256()
    recipe = {
        "schema": "ntl-r10-z296-v1",
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
        "prep_seed": int(prep_seed),
        "scope": str(scope),
        "exclusion_folds": [int(value) for value in exclusion_folds],
        "fit_id_sha256": fit_id_sha256,
        "fit_prompt_sha256": fit_prompt_sha256,
        "pca_widths": [256, 256, 256, 256],
        "output_dim": 296,
        "representation": "all_depths_diffs",
    }
    digest.update(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name in sorted(parameters):
        array = np.ascontiguousarray(parameters[name], dtype=np.float64)
        digest.update(name.encode("utf-8"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _safe_scaler_parameters(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler(copy=True)
    scaler.fit(np.asarray(values, dtype=np.float64))
    scale = np.asarray(scaler.scale_, dtype=np.float64).copy()
    scale[np.asarray(scaler.var_) == 0.0] = 1.0
    mean = np.asarray(scaler.mean_, dtype=np.float64).copy()
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any():
        raise FloatingPointError("Carrier fit scaler parameters are invalid")
    return mean, scale


def _raw_blocks(values: np.ndarray, backbone: str) -> dict[tuple[int, int], np.ndarray]:
    from whatsllm.experiments.r08 import mixer as r08_mixer

    blocks, _ = r08_mixer._extract_backbone_blocks(
        np.asarray(values), backbone, representation="all_depths_diffs"
    )
    return blocks


def _unit_rows(values: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return values / np.maximum(norms, float(floor))


def _transform_atoms(
    state: BackboneCarrierState, values: np.ndarray
) -> np.ndarray:
    blocks = _raw_blocks(values, state.name)
    unit_atoms: list[np.ndarray] = []
    for block_key, start, stop in zip(
        state.block_keys, state.block_starts, state.block_stops, strict=True
    ):
        section = slice(start, stop)
        scaled = (blocks[block_key].astype(np.float64) - state.scaler_mean[section]) / state.scaler_scale[section]
        centered = scaled - state.pca_mean[section]
        loading = state.pca_components[:, section].T
        unit_atoms.append(_unit_rows(centered @ loading))
    for index, (high, low, pool) in enumerate(state.diff_keys):
        raw_diff = blocks[(high, pool)].astype(np.float64) - blocks[(low, pool)].astype(np.float64)
        scaled_diff = (raw_diff - state.diff_means[index]) / state.diff_scales[index]
        start = state.block_starts[state.block_keys.index((high, pool))]
        stop = state.block_stops[state.block_keys.index((high, pool))]
        loading = state.pca_components[:, start:stop].T
        unit_atoms.append(_unit_rows(scaled_diff @ loading))
    return np.stack(unit_atoms, axis=1).astype(np.float32)


def _transform_to_u(state: CarrierState, x_any: Mapping[str, np.ndarray]) -> np.ndarray:
    from whatsllm.experiments.r08 import mixer as r08_mixer

    if tuple(x_any) != state.backbones:
        raise ValueError("Carrier transform backbone order must match the fitted state")
    atoms = {
        name: _transform_atoms(state.per_backbone[name], np.asarray(x_any[name]))
        for name in state.backbones
    }
    return r08_mixer.compose_uniform_carrier(atoms)


def transform_carrier(
    state: CarrierState,
    x_any: Mapping[str, np.ndarray],
    *,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Pure row-wise transform; it accepts feature arrays and no labels or IDs."""
    if not isinstance(state, CarrierState):
        raise TypeError("transform requires a fitted immutable CarrierState")
    output_dtype = np.dtype(dtype)
    if output_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError("Carrier output dtype must be float32 or float64")
    for name in state.backbones:
        values = np.asarray(x_any.get(name))
        if values.ndim != 2 or values.shape[1] != int(BACKBONE_SPECS[name]["shape"][1]):
            raise ValueError(f"Carrier input shape mismatch for {name}")
        if values.dtype.hasobject or not np.issubdtype(values.dtype, np.number) or not np.isfinite(values).all():
            raise ValueError(f"Carrier input for {name} must be finite numeric data")
        if values.shape[0] != np.asarray(x_any[state.backbones[0]]).shape[0]:
            raise ValueError("Carrier feature matrices have different row counts")
    u = _transform_to_u(state, x_any).astype(np.float64)
    y = state.nap_mu + (u - state.nap_mu) @ state.nap_A.T
    projected = ((y - state.final_mean) @ state.final_components.T) / state.final_rms
    if projected.shape[1] != 296 or not np.isfinite(projected).all():
        raise FloatingPointError("R10 carrier transform did not produce finite 296-D rows")
    return np.asarray(projected, dtype=output_dtype)


def _metadata_digests(
    ids: Sequence[Any], prompt_keys: Sequence[Any]
) -> tuple[str, str]:
    def encode(values: Sequence[Any]) -> bytes:
        return "\n".join(str(value) for value in values).encode("utf-8")

    return hashlib.sha256(encode(ids)).hexdigest(), hashlib.sha256(encode(prompt_keys)).hexdigest()


def fit_shared_carrier(
    x_train: Mapping[str, np.ndarray],
    y_train: Sequence[Any],
    prompt_keys: Sequence[Any],
    source_groups: Sequence[Any],
    ids: Sequence[Any],
    *,
    prep_code: int = 0,
    scope: str = "outer",
    exclusion_folds: Sequence[int] = (),
    official_only: bool = False,
) -> tuple[CarrierState, str]:
    """Fit the frozen 296-D carrier from fit rows only and return state + digest.

    This signature intentionally has no validation, held-out, or transform
    labels argument.  Inputs must contain Official train and P1 rows only;
    P2 and excluded Official rows enter later through ``CarrierState.transform``.
    """
    from whatsllm.experiments.r08 import bounded as r08_bounded
    from whatsllm.experiments.r08 import mixer as r08_mixer

    if tuple(x_train) != BACKBONE_ORDER:
        raise ValueError("Carrier fit must use the frozen four-backbone order")
    y = np.asarray([str(value) for value in y_train], dtype=object)
    prompts = np.asarray([str(value) for value in prompt_keys], dtype=object)
    sources = np.asarray([str(value).casefold() for value in source_groups], dtype=object)
    row_ids = np.asarray([str(value) for value in ids], dtype=object)
    n_rows = len(y)
    if any(values.ndim != 1 or len(values) != n_rows for values in (prompts, sources, row_ids)):
        raise ValueError("Carrier fit identities, labels, and prompt keys must align")
    allowed = {"official"} if official_only else {"official", "p1"}
    if (official_only and set(sources) != allowed) or (not official_only and not set(sources).issubset(allowed)):
        raise ValueError("Carrier fit received a source outside Official/P1 training rows")
    if not official_only and not {"official", "p1"}.issubset(set(sources)):
        raise ValueError("Shared R10 carrier requires Official train and P1")
    if len(set(row_ids)) != n_rows or not set(y).issubset(set(CANONICAL_LABELS)):
        raise ValueError("Carrier fit identities or labels are invalid")
    if n_rows <= 296:
        raise ValueError("R10 296-D carrier fit requires more than 296 training rows")
    order = np.lexsort((row_ids, np.where(sources == "official", 0, 1)))
    y = y[order]
    prompts = prompts[order]
    sources = sources[order]
    row_ids = row_ids[order]
    raw: dict[str, np.ndarray] = {}
    for name in BACKBONE_ORDER:
        values = np.asarray(x_train[name])
        if values.ndim != 2 or values.shape != (n_rows, int(BACKBONE_SPECS[name]["shape"][1])):
            raise ValueError(f"Carrier fit shape mismatch for {name}")
        if values.dtype != np.dtype(np.float32) or not np.isfinite(values).all():
            raise ValueError(f"Carrier fit input for {name} must be finite lossless float32")
        raw[name] = np.ascontiguousarray(values[order])

    prep_seed = H04_SEED + int(prep_code)
    per_backbone: dict[str, BackboneCarrierState] = {}
    raw_blocks_by_name: dict[str, dict[tuple[int, int], np.ndarray]] = {}
    for name in BACKBONE_ORDER:
        blocks = _raw_blocks(raw[name], name)
        raw_blocks_by_name[name] = blocks
        block_keys = tuple(r08_mixer._native_block_keys("all_depths_diffs"))
        widths = [int(blocks[key].shape[1]) for key in block_keys]
        starts: list[int] = []
        stops: list[int] = []
        offset = 0
        for width in widths:
            starts.append(offset)
            offset += width
            stops.append(offset)
        native = np.concatenate([blocks[key] for key in block_keys], axis=1).astype(np.float64)
        if min(native.shape) <= 256:
            raise ValueError("R10 backbone PCA requires more than 256 fit rows and coordinates")
        scaler_mean, scaler_scale = _safe_scaler_parameters(native)
        scaled_native = (native - scaler_mean) / scaler_scale
        pca = PCA(n_components=256, whiten=False, svd_solver="randomized", random_state=prep_seed)
        pca.fit(scaled_native)
        pca_mean = np.asarray(pca.mean_, dtype=np.float64)
        pca_components = np.asarray(pca.components_, dtype=np.float64)
        if pca_components.shape != (256, native.shape[1]) or not np.isfinite(pca_components).all():
            raise FloatingPointError("R10 backbone PCA parameters are invalid")
        diff_keys: list[tuple[int, int, int]] = []
        diff_means: list[np.ndarray] = []
        diff_scales: list[np.ndarray] = []
        for high, low in ((1, 0), (2, 1)):
            for pool in range(3):
                diff = blocks[(high, pool)].astype(np.float64) - blocks[(low, pool)].astype(np.float64)
                mean, scale = _safe_scaler_parameters(diff)
                diff_keys.append((high, low, pool))
                diff_means.append(mean)
                diff_scales.append(scale)
        per_backbone[name] = BackboneCarrierState(
            name=name,
            width=256,
            block_keys=block_keys,
            block_starts=tuple(starts),
            block_stops=tuple(stops),
            scaler_mean=_frozen_array(scaler_mean),
            scaler_scale=_frozen_array(scaler_scale),
            pca_mean=_frozen_array(pca_mean),
            pca_components=_frozen_array(pca_components),
            diff_keys=tuple(diff_keys),
            diff_means=tuple(_frozen_array(value) for value in diff_means),
            diff_scales=tuple(_frozen_array(value) for value in diff_scales),
        )

    # Transform fit rows with the same frozen, FP32 atom and uniform composition
    # path used by independent inference.
    atoms_by_backbone = {
        name: _transform_atoms(per_backbone[name], raw[name]) for name in BACKBONE_ORDER
    }
    u_train = r08_mixer.compose_uniform_carrier(atoms_by_backbone).astype(np.float64)

    grouped: dict[str, list[int]] = {}
    source_by_prompt: dict[str, str] = {}
    for index, (prompt, source) in enumerate(zip(prompts, sources, strict=True)):
        prior = source_by_prompt.setdefault(prompt, source)
        if prior != source:
            raise ValueError("A carrier prompt cannot mix Official and P1 rows")
        grouped.setdefault(prompt, []).append(index)
    ordered_prompts = tuple(sorted(grouped))
    prompt_tensor = np.empty((len(ordered_prompts), 18, 1024), dtype=np.float64)
    prompt_sources: list[str] = []
    for position, prompt in enumerate(ordered_prompts):
        rows = grouped[prompt]
        if len(rows) != 18:
            raise ValueError("NAP fit accepts only complete 18-class Official/P1 prompts")
        indices = [LABEL_TO_INDEX[str(y[row])] for row in rows]
        if len(set(indices)) != 18:
            raise ValueError("NAP fit prompt contains duplicated or missing classes")
        for row, class_index in zip(rows, indices, strict=True):
            prompt_tensor[position, class_index] = u_train[row]
        prompt_sources.append(source_by_prompt[prompt])
    scatter = r08_bounded._compute_scatter_moments(
        prompt_tensor,
        prompt_sources,
        eta_source=0.0,
        prompt_keys=ordered_prompts,
    )
    dual = r08_bounded.fit_bounded_operator(scatter, arm="12", head_seed=prep_seed, max_rank=32)
    whole = r08_bounded.fit_bounded_operator(
        scatter,
        arm="10",
        head_seed=prep_seed,
        max_rank=32,
        target_rank=dual.rank,
    )
    nap_mu = _frozen_array(whole.mu)
    nap_A = _frozen_array(whole.A)
    y_fit = nap_mu + (u_train - nap_mu) @ nap_A.T

    final_mean = y_fit.mean(axis=0, dtype=np.float64)
    centered = y_fit - final_mean
    _left, _singular, right = np.linalg.svd(centered, full_matrices=False)
    components = np.asarray(right[:296], dtype=np.float64)
    pivots = np.argmax(np.abs(components), axis=1)
    signs = components[np.arange(296), pivots]
    components[signs < 0.0] *= -1.0
    projected_fit = centered @ components.T
    final_rms = float(np.sqrt(np.mean(projected_fit * projected_fit, dtype=np.float64)))
    if not np.isfinite(final_rms) or final_rms <= 1e-12:
        raise FloatingPointError("R10 final PCA global fit RMS is invalid")

    id_digest, prompt_digest = _metadata_digests(row_ids, ordered_prompts)
    immutable_per_backbone = MappingProxyType(dict(per_backbone))
    provisional = CarrierState(
        backbones=BACKBONE_ORDER,
        per_backbone=immutable_per_backbone,
        nap_mu=nap_mu,
        nap_A=nap_A,
        final_mean=_frozen_array(final_mean),
        final_components=_frozen_array(components),
        final_rms=final_rms,
        prep_seed=prep_seed,
        scope=str(scope),
        exclusion_folds=tuple(sorted({int(value) for value in exclusion_folds})),
        fit_id_sha256=id_digest,
        fit_prompt_sha256=prompt_digest,
        carrier_sha256="",
    )
    digest = _carrier_digest(
        _carrier_parameter_arrays(provisional),
        prep_seed=prep_seed,
        scope=str(scope),
        exclusion_folds=provisional.exclusion_folds,
        fit_id_sha256=id_digest,
        fit_prompt_sha256=prompt_digest,
    )
    state = CarrierState(
        **{
            **provisional.__dict__,
            "carrier_sha256": digest,
        }
    )
    return state, digest


def fit_fold_safe_carrier(
    cache: Mapping[str, Any],
    reference_data: Mapping[str, pd.DataFrame],
    *,
    scope: str,
    exclusion_folds: Sequence[int],
    official_only: bool = False,
) -> tuple[CarrierState, str]:
    """Select only permitted fit rows from a verified cache, then fit z296.

    The row-index four-field join is checked before feature slicing. Excluded
    Official rows and every P2 row are never forwarded to the fit routine.
    """
    if not {"row_index_identity", "arrays"}.issubset(cache):
        raise ValueError("Verified cache must contain its four-field identity join and arrays")
    if not {"dev", "p1", "p2"}.issubset(reference_data):
        raise ValueError("Verified references must contain Dev, P1, and P2 identities")
    prep_code = exclusion_code(exclusion_folds, scope=scope)
    identity = cache["row_index_identity"]
    fields = ["id", "prompt_id", "label", "source_group"]
    if not isinstance(identity, pd.DataFrame) or not set(fields).issubset(identity.columns):
        raise ValueError("Cache identity must expose id, prompt_id, label, and source_group")
    reference_parts: list[pd.DataFrame] = []
    for name in ("dev", "p1", "p2"):
        frame = reference_data[name]
        required = {"id", "prompt_id", "label", "source_group", "prompt_key"}
        if not required.issubset(frame.columns):
            raise ValueError(f"Verified {name.upper()} identity frame is incomplete")
        part = frame.copy()
        if name == "dev":
            if "fold" not in part.columns:
                raise ValueError("Dev fit selection requires frozen fold identities")
        else:
            part["fold"] = -1
        reference_parts.append(part)
    joined = pd.concat(reference_parts, ignore_index=True)
    if joined["id"].astype(str).duplicated().any() or identity["id"].astype(str).duplicated().any():
        raise ValueError("Cache and reference IDs must be unique")
    expected_identity = joined[fields].astype(str).sort_values("id", kind="stable").reset_index(drop=True)
    actual_identity = identity[fields].astype(str).sort_values("id", kind="stable").reset_index(drop=True)
    if not actual_identity.equals(expected_identity):
        raise ValueError("Cache and verified R06/D2 four-column identities disagree")
    id_to_position = {
        str(row_id): position for position, row_id in enumerate(identity["id"].astype(str).tolist())
    }
    selected_indices: list[int] = []
    fit_labels: list[str] = []
    fit_prompts: list[str] = []
    fit_sources: list[str] = []
    fit_ids: list[str] = []
    excluded = {int(value) for value in exclusion_folds}
    for row in joined.itertuples(index=False):
        source = str(row.source_group).casefold()
        if source == "official":
            if int(row.fold) in excluded:
                continue
        elif source == "p1":
            if official_only:
                continue
        else:
            continue
        row_id = str(row.id)
        selected_indices.append(id_to_position[row_id])
        fit_labels.append(str(row.label))
        fit_prompts.append(str(row.prompt_key))
        fit_sources.append(source)
        fit_ids.append(row_id)
    if not selected_indices:
        raise ValueError("R10 fold-safe carrier has no permitted fit rows")
    arrays = cache["arrays"]
    train_features: dict[str, np.ndarray] = {}
    for name in BACKBONE_ORDER:
        values = np.asarray(arrays.get(name))
        if values.ndim != 2 or values.shape[0] != len(identity):
            raise ValueError(f"Verified cache row alignment failed for {name}")
        train_features[name] = values[np.asarray(selected_indices, dtype=np.int64)]
    return fit_shared_carrier(
        train_features,
        fit_labels,
        fit_prompts,
        fit_sources,
        fit_ids,
        prep_code=prep_code,
        scope=scope,
        exclusion_folds=exclusion_folds,
        official_only=official_only,
    )


def carrier_cache_key(
    *, scope: str, exclusion_folds: Sequence[int], fit_id_sha256: str, recipe: str = "z296-v1"
) -> str:
    """Hash complete scope and exclusion identity, even where numeric codes collide."""
    payload = {
        "scope_tag": SCOPE_TAG,
        "scope": str(scope),
        "exclusion_folds": sorted({int(value) for value in exclusion_folds}),
        "fit_id_sha256": str(fit_id_sha256),
        "recipe": str(recipe),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def exclusion_code(folds: Sequence[int], *, scope: str) -> int:
    """Return the memo's outer or unordered-pair preprocessing code."""
    values = tuple(sorted({int(value) for value in folds}))
    if any(value not in range(5) for value in values) or len(values) not in (1, 2):
        raise ValueError("R10 exclusion must contain one outer or two inner folds")
    if str(scope) == "outer" and len(values) == 1:
        return values[0]
    if str(scope) == "inner" and len(values) == 2:
        return 5 * values[0] + values[1] + 1
    raise ValueError("R10 scope and exclusion set disagree")


def _metric_summary(labels: Sequence[Any], probs: np.ndarray) -> dict[str, float | int]:
    y = np.asarray([LABEL_TO_INDEX[str(value)] for value in labels], dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if p.shape != (len(y), 18) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError("Replay probability matrix is invalid")
    hits = int((np.argmax(p, axis=1) == y).sum())
    ll = float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean())
    return {"exact_hits": hits, "multi_class_log_loss": ll}


def load_archived_anchor_replay(
    project_root: str | os.PathLike[str] = ".",
) -> dict[str, Any]:
    """Replay frozen R06A/R07/R08 anchors and return the eight B8 members."""
    from whatsllm.experiments.r08 import factorial as r08_factorial
    from whatsllm.experiments.r09 import contracts as r09

    root = _project_root(project_root)
    frozen = verify_r10_freeze(root)
    registry = frozen["registry"]
    r07_replay = r08_factorial.verify_archived_r07_replay(root)
    r09_replay = r09.verify_r09_archived_anchors(root)
    if r07_replay.get("status") != "ARCHIVED_REPLAY_VERIFIED":
        raise ValueError("R07 archived replay failed its verified status")
    if r09_replay.get("status") != "ARCHIVED_R09_ANCHORS_VERIFIED":
        raise ValueError("R09 archived anchor validation failed")

    expected_leaf_hashes: set[str] = set()
    for value in registry["archive"]["members"].values():
        records = value if isinstance(value, list) else [value]
        for record in records:
            expected_leaf_hashes.add(str(record["sha256"]))
    actual_leaf_hashes = set(r07_replay["sha256"].values()) | set(r09_replay["sha256"].values())
    if not expected_leaf_hashes.issubset(actual_leaf_hashes):
        raise ValueError("R10 registry archive leaf hashes disagree with replayed inputs")

    member_matrices = np.stack(r07_replay["b8_voters"], axis=0).astype(np.float64)
    if member_matrices.shape != (8, 900, 18):
        raise ValueError("Archived B8 members must be eight individually aligned 900×18 matrices")
    dev_ids = r07_replay["dev"]["id"].astype(str).to_numpy()
    r09_ids = r09_replay["dev"]["id"].astype(str).to_numpy()
    if not np.array_equal(dev_ids, r09_ids) or len(set(dev_ids)) != 900:
        raise ValueError("Archived replay predictions are not aligned by canonical Dev ID")
    q_c = np.asarray(r07_replay["probabilities"]["A2"], dtype=np.float64)
    q_n = np.asarray(r09_replay["probabilities"]["Row10"], dtype=np.float64)
    row06 = np.asarray(r09_replay["probabilities"]["Row06"], dtype=np.float64)
    if any(value.shape != (900, 18) for value in (q_c, q_n, row06)):
        raise ValueError("Archived q_C/q_N/Row06 shapes are invalid")

    from whatsllm.experiments.r08.factorial import logpool_probs

    row06_b8 = logpool_probs([*r07_replay["b8_voters"], row06], eps=1e-12)
    replay_metrics = dict(r09_replay["metrics"])
    replay_metrics["Row06+B8"] = _metric_summary(r07_replay["dev"]["model"], row06_b8)
    expected = {
        "7g": 371,
        "B8": 384,
        "C9": 406,
        "Row10+B8": 411,
        "Row06+B8": 405,
    }
    for name, hits in expected.items():
        if int(replay_metrics[name]["exact_hits"]) != hits:
            raise ValueError(f"Archived anchor hit mismatch for {name}")
    for name, pinned in (("C9", 1.6987145069241831), ("Row10+B8", 1.6304149365639862)):
        if not np.isclose(float(replay_metrics[name]["multi_class_log_loss"]), pinned, atol=1e-12, rtol=0.0):
            raise ValueError(f"Archived anchor log-loss mismatch for {name}")
    replay_metrics["ref_7g"] = replay_metrics["7g"]
    replay_metrics["ref_B8"] = replay_metrics["B8"]
    replay_metrics["ref_C9"] = replay_metrics["C9"]
    replay_metrics["r08_Row10_B8"] = replay_metrics["Row10+B8"]
    replay_metrics["r08_Row06_B8"] = replay_metrics["Row06+B8"]
    member_matrices.setflags(write=False)
    q_c = _frozen_array(q_c)
    q_n = _frozen_array(q_n)
    row06_b8 = _frozen_array(row06_b8)
    ids_copy = dev_ids.copy()
    ids_copy.setflags(write=False)
    return {
        "status": "R10_ARCHIVED_REPLAY_VERIFIED",
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
        "dev_ids": ids_copy,
        "b8_members": member_matrices,
        "q_C": q_c,
        "q_N": q_n,
        "Row06_B8": row06_b8,
        "metrics": replay_metrics,
        "member_sha256": r07_replay["sha256"],
        "r08_sha256": r09_replay["sha256"],
    }


def verify_and_load_r07_cache(
    project_root: str | os.PathLike[str] = ".",
    *,
    reference_data: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Verify all four frozen cache arrays and the four-column identity join."""
    from whatsllm.experiments.r09 import contracts as r09

    root = _project_root(project_root)
    frozen = verify_r10_freeze(root)
    registry_cache = frozen["registry"]["cache"]
    cache_paths = [
        "runs/NTL-R07/frozen_embeddings_v2/row_index.parquet",
        *[f"runs/NTL-R07/frozen_embeddings_v2/{name}.npy" for name in BACKBONE_ORDER],
    ]
    validated = [
        validate_artifact_path(path, project_root=root, role="frozen_cache")
        for path in cache_paths
    ]
    diag_path = validate_artifact_path(
        "research/NTL-R08/f3_layer_diagnostics.json", project_root=root, role="archive_research"
    )
    diag_digest = _sha256_file(diag_path)
    if diag_digest != R08_F3_DIAGNOSTICS_SHA256:
        raise ValueError("Pinned R08 cache audit digest mismatch")
    with diag_path.open("rb") as handle:
        raw = json.loads(handle.read().decode("utf-8"))
    audit = raw.get("cache_audit", raw)
    expected = {
        "row_index.parquet": registry_cache["row_index_sha256"],
        "backbones": {
            name: {"sha256": registry_cache["backbones"][name]["sha256"]}
            for name in BACKBONE_ORDER
        },
    }
    audit_map: dict[str, str] = {
        "row_index.parquet": str(audit.get("row_index.parquet") or audit.get("row_index_sha256")),
    }
    for name in BACKBONE_ORDER:
        value = audit.get(f"{name}.npy")
        if value is None:
            value = audit.get("backbones", {}).get(name, {}).get("sha256")
        audit_map[name] = str(value)
    if audit_map["row_index.parquet"] != expected["row_index.parquet"] or any(
        audit_map[name] != expected["backbones"][name]["sha256"] for name in BACKBONE_ORDER
    ):
        raise ValueError("R10 registry cache hashes disagree with the pinned R08 audit")
    if reference_data is None:
        reference_data = verify_split_and_admission_r10(root)
    loaded = r09.verify_and_load_r07_cache(
        "runs/NTL-R07/frozen_embeddings_v2",
        project_root=root,
        expected_audit=expected,
        backbones=BACKBONE_ORDER,
        expected_row_count=TOTAL_CACHE_ROWS,
        reference_data=reference_data,
    )
    if loaded["sha256"].get("row_index.parquet") != expected["row_index.parquet"]:
        raise ValueError("R07 cache row index SHA mismatch")
    row_index = loaded["row_index"].copy()
    row_index["label"] = row_index["model"].astype(str)
    row_index["prompt_id"] = row_index["prompt_key"].astype(str).str.split("::", n=1).str[-1]
    row_index["source_group"] = row_index["source_group"].astype(str)
    actual_identity = row_index[["id", "prompt_id", "label", "source_group"]].astype(str).reset_index(drop=True)
    expected_identity = pd.concat(
        [reference_data[name][["id", "prompt_id", "label", "source_group"]] for name in ("dev", "p1", "p2")],
        ignore_index=True,
    ).astype(str)
    expected_identity = expected_identity.sort_values("id", kind="stable").reset_index(drop=True)
    if not actual_identity.sort_values("id", kind="stable").reset_index(drop=True).equals(expected_identity):
        raise ValueError("R07 cache four-column identity join mismatch")
    loaded["row_index_identity"] = actual_identity
    for name in BACKBONE_ORDER:
        if loaded["arrays"][name].shape != tuple(registry_cache["backbones"][name]["shape"]):
            raise ValueError(f"R07 cache dimensions mismatch for {name}")
    return loaded


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _assert_no_home_strings(value: Any) -> None:
    if isinstance(value, str):
        if (
            _HOME_FRAGMENT_RE.search(value)
            or value.startswith(("/", "~/"))
            or "\\" in value
            or re.match(r"^[A-Za-z]:[/\\]", value)
        ):
            raise ValueError("Serialized artifacts cannot contain absolute paths")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _assert_no_home_strings(str(key))
            _assert_no_home_strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_no_home_strings(item)


def _output_path_for_write(
    path: str | os.PathLike[str], project_root: str | os.PathLike[str]
) -> tuple[pathlib.Path, pathlib.Path]:
    raw = _raw_posix(path)
    pure = pathlib.PurePosixPath(raw)
    if not any(_under(pure, root_name) for root_name in _ROLE_ROOTS["r10_output"]):
        raise ValueError("R10 immutable outputs must stay in the R10 output roots")
    root = _project_root(project_root)
    target = validate_artifact_path(
        raw, project_root=root, role="r10_output", must_exist=False, for_write=True
    )
    parent_rel = pure.parent
    parent = root.joinpath(*parent_rel.parts)
    try:
        parent.relative_to(root)
    except ValueError as exc:
        raise ValueError("Output parent is outside the project") from exc
    cursor = root
    for component in parent.relative_to(root).parts:
        cursor = cursor / component
        try:
            mode = os.lstat(cursor).st_mode
        except OSError as exc:
            raise ValueError("Output parent directory must already exist") from exc
        if stat.S_ISLNK(mode) or not stat.S_ISDIR(mode):
            raise ValueError("Output parent components must be real directories")
    return target, root


def _exclusive_write(path: pathlib.Path, payload: bytes) -> str:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    with os.fdopen(descriptor, "wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return hashlib.sha256(payload).hexdigest()


def write_immutable_json(
    path: str | os.PathLike[str],
    payload: Mapping[str, Any],
    *,
    project_root: str | os.PathLike[str] = ".",
) -> str:
    """Create a new stamped JSON artifact without replacing an existing file."""
    if not isinstance(payload, Mapping):
        raise TypeError("Immutable JSON payload must be a mapping")
    target, _root = _output_path_for_write(path, project_root)
    value = dict(payload)
    if "scope_tag" in value and value["scope_tag"] != SCOPE_TAG:
        raise ValueError("Artifact scope stamp mismatch")
    if "submission_clearance" in value and value["submission_clearance"] != SUBMISSION_CLEARANCE:
        raise ValueError("Artifact clearance stamp mismatch")
    value["scope_tag"] = SCOPE_TAG
    value["submission_clearance"] = SUBMISSION_CLEARANCE
    _assert_no_home_strings(value)
    return _exclusive_write(target, _canonical_json_bytes(value))


def write_immutable_npz(
    path: str | os.PathLike[str],
    arrays: Mapping[str, Any],
    *,
    project_root: str | os.PathLike[str] = ".",
) -> str:
    """Create a stamped numeric NPZ artifact using an exclusive new-file write."""
    target, _root = _output_path_for_write(path, project_root)
    if not arrays or any(not isinstance(key, str) or not key for key in arrays):
        raise ValueError("NPZ payload must have named arrays")
    normalized: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        _assert_no_home_strings(name)
        array = np.asarray(value)
        if array.dtype.hasobject or not np.issubdtype(array.dtype, np.number):
            raise ValueError("NPZ values must be numeric arrays")
        if not np.isfinite(array).all():
            raise ValueError("NPZ values must be finite")
        normalized[name] = np.ascontiguousarray(array)
    normalized["scope_tag"] = np.asarray(SCOPE_TAG)
    normalized["submission_clearance"] = np.asarray(SUBMISSION_CLEARANCE)
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **normalized)
    return _exclusive_write(target, buffer.getvalue())


def capture_numerical_environment() -> dict[str, Any]:
    """Capture deterministic runtime package/platform/thread pins and their hash."""
    package_names = {
        "scipy": "scipy",
        "pandas": "pandas",
        "scikit-learn": "scikit-learn",
        "torch": "torch",
        "pyarrow": "pyarrow",
    }
    versions: dict[str, str] = {"python": platform_module.python_version(), "numpy": np.__version__}
    for key, package in package_names.items():
        try:
            versions[key] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = "unavailable"
    try:
        import torch

        torch_threads: int | None = int(torch.get_num_threads())
    except Exception:
        torch_threads = None
    try:
        from threadpoolctl import threadpool_info

        pool_counts = sorted(
            int(item["num_threads"])
            for item in threadpool_info()
            if isinstance(item.get("num_threads"), int)
        )
    except Exception:
        pool_counts = []
    cpu_threads = {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        "torch": torch_threads,
        "threadpoolctl": pool_counts,
        "maximum": 16,
    }
    environment = {
        **versions,
        "platform": platform_module.platform(aliased=True, terse=True),
        "cpu_threads": cpu_threads,
    }
    digest = hashlib.sha256(_canonical_json_bytes(environment)).hexdigest()
    return {"environment": environment, "sha256": digest}


def make_stage_binding(
    stage: str,
    *,
    inputs: Mapping[str, Any],
    exclusions: Sequence[int] = (),
    recipe: str,
    source_hashes: Mapping[str, str],
    backend: str,
    seed: int,
    parent_hashes: Sequence[str] = (),
    numerical_environment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the immutable identity bound to each stage and skip-completed check."""
    env = dict(numerical_environment or capture_numerical_environment())
    value = {
        "stage": str(stage),
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
        "inputs": dict(inputs),
        "exclusions": sorted({int(value) for value in exclusions}),
        "recipe": str(recipe),
        "source_hashes": dict(source_hashes),
        "backend": str(backend),
        "seed": int(seed),
        "parent_hashes": sorted(str(value) for value in parent_hashes),
        "numerical_environment": env["environment"],
        "numerical_environment_sha256": env["sha256"],
    }
    _assert_no_home_strings(value)
    return value


def configure_cpu_threads(threads: int = 16, *, require_threadpoolctl: bool = False) -> dict[str, Any]:
    """Cap OpenMP, BLAS, NumExpr, Torch, and threadpoolctl at sixteen threads."""
    global _ACTIVE_THREADPOOL_LIMITER
    count = int(threads)
    if count < 1 or count > 16:
        raise ValueError("R10 CPU thread limit must be between 1 and 16")
    values = {
        "OMP_NUM_THREADS": str(count),
        "MKL_NUM_THREADS": str(count),
        "OPENBLAS_NUM_THREADS": str(count),
        "NUMEXPR_NUM_THREADS": str(count),
    }
    os.environ.update(values)
    state: dict[str, Any] = {"environment": values, "torch": None, "threadpoolctl": False}
    try:
        import torch

        torch.set_num_threads(count)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        state["torch"] = int(torch.get_num_threads())
    except Exception:
        pass
    try:
        import threadpoolctl

        _ACTIVE_THREADPOOL_LIMITER = threadpoolctl.threadpool_limits(limits=count)
        state["threadpoolctl"] = True
    except ImportError:
        if require_threadpoolctl:
            raise RuntimeError("R10 requires threadpoolctl to enforce CPU limits")
    return state


def _csv_rows(output: Any) -> list[list[str]]:
    if isinstance(output, bytes):
        output = output.decode("utf-8")
    if isinstance(output, str):
        rows = csv.reader(io.StringIO(output))
        return [
            [cell.strip() for cell in row]
            for row in rows
            if row and not (len(row) == 1 and not row[0].strip())
        ]
    if isinstance(output, Sequence):
        parsed: list[list[str]] = []
        for row in output:
            if isinstance(row, bytes):
                row = row.decode("utf-8")
            if isinstance(row, str):
                parsed.extend(_csv_rows(row))
            elif isinstance(row, Sequence):
                normalized = [str(cell).strip() for cell in row]
                if normalized and not (len(normalized) == 1 and not normalized[0]):
                    parsed.append(normalized)
            else:
                raise ValueError("GPU inventory contains a non-row value")
        return parsed
    raise ValueError("GPU inventory query returned an unsupported result")


def _query_gpu(args: Sequence[str], query_fn: Any = None) -> Any:
    if query_fn is not None:
        if callable(query_fn):
            return query_fn(args)
        if isinstance(query_fn, Mapping):
            key = " ".join(args)
            if key in query_fn:
                return query_fn[key]
            short = args[0]
            if short in query_fn:
                return query_fn[short]
        raise ValueError("GPU query stub does not contain the requested inventory")
    completed = subprocess.run(
        ["nvidia-smi", *args], check=True, capture_output=True, text=True, timeout=15
    )
    return completed.stdout


def _mib(value: Any) -> int:
    text = str(value).strip().casefold()
    if text in {"", "n/a", "[n/a]", "not supported"}:
        raise ValueError("GPU inventory contains an unknown memory value")
    try:
        number = float(text)
    except (TypeError, ValueError) as exc:
        raise ValueError("GPU inventory contains a non-numeric memory value") from exc
    if not np.isfinite(number) or number < 0 or not number.is_integer():
        raise ValueError("GPU inventory contains an invalid memory value")
    return int(number)


def _inventory_integer(value: Any, field: str, *, minimum: int = 0) -> int:
    text = str(value).strip()
    if not re.fullmatch(r"[0-9]+", text):
        raise ValueError(f"GPU inventory has a non-numeric {field}")
    parsed = int(text)
    if parsed < minimum:
        raise ValueError(f"GPU inventory has an invalid {field}")
    return parsed


def _inventory_rows(rows: Sequence[Sequence[str]], expected_columns: int, inventory: str) -> None:
    for row_number, row in enumerate(rows, start=1):
        if len(row) != expected_columns:
            raise ValueError(
                f"{inventory} row {row_number} has {len(row)} columns; expected {expected_columns}"
            )


def check_gpu_safety(
    gpu_id: int,
    *,
    max_used_mib: int = 2000,
    foreign_process_mib: int = 500,
    query_fn: Any = None,
    own_pids: Iterable[int] | None = None,
    child_pids: Iterable[int] = (),
    in_flight: bool = False,
    authorized_gpu_ids: Iterable[int] = _PREFERRED_PHYSICAL_GPUS,
    workload: str | None = None,
    deberta_backward: bool = False,
    backbone: str | None = None,
    backward: bool = False,
) -> dict[str, Any]:
    """Fail-closed physical GPU check with own-PID-aware in-flight accounting."""
    physical = int(gpu_id)
    allowed = {int(value) for value in authorized_gpu_ids}
    state: dict[str, Any] = {
        "gpu_id": physical,
        "safe": False,
        "status": "OCCUPIED_UNSAFE",
        "memory_used_mib": None,
        "own_allocated_mib": 0,
        "non_own_memory_mib": None,
        "active_processes": [],
        "competing_processes": [],
        "in_flight": bool(in_flight),
        "reason": "GPU state has not been verified",
    }
    if physical in _PERMANENT_GPU_EXCLUSIONS or physical not in _ALLOWED_PHYSICAL_GPUS or physical not in allowed:
        state["reason"] = "Physical GPU is not explicitly authorized for R10"
        return state
    if int(max_used_mib) < 1 or int(foreign_process_mib) < 0:
        raise ValueError("GPU memory thresholds are invalid")
    is_deberta_backprop = (bool(deberta_backward or backward) and (
        str(backbone or "").casefold().startswith("deberta")
        or not backbone
    )) or str(workload or "").casefold() in {
        "deberta_backward",
        "deberta_backprop",
        "deberta-v3-large-backward",
    }
    if physical == 4 and is_deberta_backprop:
        state["reason"] = "DeBERTa backward is forbidden on physical GPU 4"
        return state
    gpu_query = ("--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits")
    uuid_query = ("--query-gpu=index,uuid", "--format=csv,noheader,nounits")
    app_query = ("--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits")
    try:
        gpu_rows = _csv_rows(_query_gpu(gpu_query, query_fn))
        uuid_rows = _csv_rows(_query_gpu(uuid_query, query_fn))
        app_rows = _csv_rows(_query_gpu(app_query, query_fn))
        _inventory_rows(gpu_rows, 3, "GPU stats")
        _inventory_rows(uuid_rows, 2, "GPU UUID")
        _inventory_rows(app_rows, 4, "compute-apps")
        stats: dict[int, tuple[int, int]] = {}
        for row_number, row in enumerate(gpu_rows, start=1):
            index = _inventory_integer(row[0], f"GPU stats row {row_number} index")
            memory = _mib(row[1])
            utilization_value = row[2].strip().casefold()
            utilization = 0 if utilization_value in {"n/a", "[n/a]"} else _mib(row[2])
            if index in stats:
                raise ValueError(f"GPU stats contains duplicate GPU index {index}")
            stats[index] = (memory, utilization)
        uuids: dict[int, str] = {}
        for row_number, row in enumerate(uuid_rows, start=1):
            index = _inventory_integer(row[0], f"GPU UUID row {row_number} index")
            uuid = row[1].strip()
            if not uuid:
                raise ValueError(f"GPU UUID row {row_number} has an empty UUID")
            if index in uuids:
                raise ValueError(f"GPU UUID inventory contains duplicate GPU index {index}")
            uuids[index] = uuid
        if physical not in stats or physical not in uuids:
            state["reason"] = "GPU is absent from the live inventory"
            return state
        memory_used, utilization = stats[physical]
        gpu_uuid = uuids[physical]
        uuid_to_index = {uuid: index for index, uuid in uuids.items()}
        if len(uuid_to_index) != len(uuids):
            raise ValueError("GPU UUID inventory contains a duplicate UUID")
        owned = {os.getpid()} if own_pids is None and in_flight else set()
        if own_pids is not None:
            owned = {int(pid) for pid in own_pids}
        owned.update(int(pid) for pid in child_pids)
        active: list[dict[str, Any]] = []
        foreign: list[dict[str, Any]] = []
        own_memory = 0
        for row_number, row in enumerate(app_rows, start=1):
            row_uuid = row[0].strip()
            if not row_uuid or row_uuid not in uuid_to_index:
                raise ValueError(f"compute-apps row {row_number} has an unreadable or unknown GPU UUID")
            pid = _inventory_integer(row[1], f"compute-apps row {row_number} PID", minimum=1)
            process_name = row[2].strip()
            if not process_name:
                raise ValueError(f"compute-apps row {row_number} has an empty process name")
            used = _mib(row[3])
            if row_uuid != gpu_uuid:
                continue
            process = {"pid": pid, "process_name": process_name, "used_memory_mib": used}
            active.append(process)
            if pid in owned:
                own_memory += used
            elif used >= int(foreign_process_mib):
                foreign.append(process)
        non_own = max(0, memory_used - own_memory) if in_flight else memory_used
        safe = non_own < int(max_used_mib) and not foreign
        state.update(
            {
                "safe": safe,
                "status": "SAFE" if safe else "OCCUPIED_UNSAFE",
                "memory_used_mib": memory_used,
                "utilization_gpu": utilization,
                "gpu_uuid": gpu_uuid,
                "active_processes": active,
                "competing_processes": foreign,
                "own_allocated_mib": own_memory,
                "non_own_memory_mib": non_own,
                "reason": "GPU is below the memory limit with no foreign process at or above 500 MiB" if safe else "Foreign GPU use exceeds the R10 safety gate",
            }
        )
        return state
    except Exception as exc:
        state["reason"] = f"Malformed or unreadable GPU inventory: {exc}"
        state["error"] = type(exc).__name__
        return state


def select_r10_device(
    preferred_gpu: int | None = None,
    *,
    fallback_cpu_threads: int = 16,
    allow_cuda: bool = False,
    query_fn: Any = None,
    authorized_gpu_ids: Iterable[int] = _PREFERRED_PHYSICAL_GPUS,
    workload: str | None = None,
    backbone: str | None = None,
    backward: bool = False,
    require_threadpoolctl: bool = False,
) -> dict[str, Any]:
    """Select an authorized idle GPU or a CPU capped at sixteen threads."""
    if not 1 <= int(fallback_cpu_threads) <= 16:
        raise ValueError("R10 CPU thread limit must be between 1 and 16")
    authorized = tuple(dict.fromkeys(int(value) for value in authorized_gpu_ids))
    if any(value in _PERMANENT_GPU_EXCLUSIONS or value not in _ALLOWED_PHYSICAL_GPUS for value in authorized):
        raise ValueError("R10 physical GPU authorization contains a permanently excluded/unknown GPU")
    thread_state = configure_cpu_threads(fallback_cpu_threads, require_threadpoolctl=require_threadpoolctl)
    prior_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    safety: dict[str, Any] = {"safe": False, "reason": "CUDA is disabled by caller"}
    candidates: list[int] = []
    if preferred_gpu is not None:
        candidates.append(int(preferred_gpu))
    candidates.extend(value for value in (*_PREFERRED_PHYSICAL_GPUS, 4, 5) if value in authorized and value not in candidates)
    if allow_cuda:
        for candidate in candidates:
            safety = check_gpu_safety(
                candidate,
                query_fn=query_fn,
                authorized_gpu_ids=authorized,
                workload=workload,
                backbone=backbone,
                backward=backward,
            )
            if not safety.get("safe"):
                continue
            os.environ["CUDA_VISIBLE_DEVICES"] = str(candidate)
            try:
                import torch

                available = bool(torch.cuda.is_available())
            except Exception:
                available = False
            if available:
                return {
                    "device": "cuda:0",
                    "physical_gpu": candidate,
                    "cuda_visible_devices": str(candidate),
                    "cpu_threads": int(fallback_cpu_threads),
                    "threadpool_limit_state": thread_state,
                    "gpu_safety": safety,
                }
    if prior_visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = prior_visible
    return {
        "device": "cpu",
        "physical_gpu": None,
        "cuda_visible_devices": None,
        "cpu_threads": int(fallback_cpu_threads),
        "threadpool_limit_state": thread_state,
        "gpu_safety": safety,
    }


class ComputeContentionError(RuntimeError):
    """Safe-stop signal when this R10 task loses its authorized GPU allocation."""

    def __init__(self, status: Mapping[str, Any]):
        self.status = dict(status)
        super().__init__(f"GPU {self.status.get('gpu_id')} became unsafe")


class ContentionMonitor:
    """Poll live GPU state at boundaries and while an R10 task is in flight."""

    def __init__(
        self,
        gpu_id: int,
        *,
        query_fn: Any = None,
        authorized_gpu_ids: Iterable[int] = _PREFERRED_PHYSICAL_GPUS,
        own_pids: Iterable[int] | None = None,
        child_pids: Iterable[int] = (),
        in_flight: bool = True,
        interval_seconds: float = 60.0,
        workload: str | None = None,
        backbone: str | None = None,
        backward: bool = False,
        clock_fn: Any = time.monotonic,
    ) -> None:
        self.gpu_id = int(gpu_id)
        self.query_fn = query_fn
        self.authorized_gpu_ids = tuple(int(value) for value in authorized_gpu_ids)
        self.own_pids = {os.getpid()} if own_pids is None else {int(value) for value in own_pids}
        self.child_pids = {int(value) for value in child_pids}
        self.in_flight = bool(in_flight)
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.workload = workload
        self.backbone = backbone
        self.backward = bool(backward)
        self.clock_fn = clock_fn
        self.last_check_time: float | None = None
        self.last_status: dict[str, Any] | None = None

    def check(self) -> dict[str, Any]:
        status = check_gpu_safety(
            self.gpu_id,
            query_fn=self.query_fn,
            own_pids=self.own_pids,
            child_pids=self.child_pids,
            in_flight=self.in_flight,
            authorized_gpu_ids=self.authorized_gpu_ids,
            workload=self.workload,
            backbone=self.backbone,
            backward=self.backward,
        )
        self.last_check_time = self.clock_fn()
        self.last_status = status
        if not status.get("safe"):
            raise ComputeContentionError(status)
        return status

    def fit_boundary(self) -> dict[str, Any]:
        return self.check()

    def check_if_due(self, *, force: bool = False) -> dict[str, Any] | None:
        now = self.clock_fn()
        if force or self.last_check_time is None or now - self.last_check_time >= self.interval_seconds:
            return self.check()
        return None


def __getattr__(name: str) -> Any:
    """Lazily expose the strict, read-only R09-verified R07 cache loader."""
    if name == "load_r07_cache":
        return verify_and_load_r07_cache
    raise AttributeError(name)


__all__ = [
    "BACKBONE_ORDER",
    "BACKBONE_SPECS",
    "CANONICAL_LABELS",
    "CarrierState",
    "BackboneCarrierState",
    "ComputeContentionError",
    "ContentionMonitor",
    "DERIVED_FAMILY_PRIORS",
    "FAMILY_GROUP_UNION",
    "FAMILY_INDICES",
    "FAMILY_MAP",
    "FAMILY_MAPPING",
    "FAMILY_PRIORS",
    "FAMILY_TO_GROUP",
    "GROUP_LABELS",
    "GROUP_FAMILY_UNION",
    "GROUP_INDICES",
    "GROUP_MAP",
    "GROUP_MAPPING",
    "GROUP_PRIORS",
    "H04_PARTITION",
    "H04_RANDOM_PARTITION",
    "NATURAL_GROUP_PRIORS",
    "PAIR_EDGES",
    "PRIMARY_ALPHA",
    "PRIMARY_OUTPUT",
    "R06_SPLIT_SHA256",
    "R10_DESIGN_MEMO_SHA256",
    "R10_EXPERIMENT_REGISTRY_SHA256",
    "SCOPE_TAG",
    "SIX_FAMILY_INDICES",
    "SIX_FAMILY_PRIORS",
    "SUBMISSION_CLEARANCE",
    "aggregate_probabilities",
    "capture_numerical_environment",
    "carrier_cache_key",
    "check_gpu_safety",
    "compute_d2_class_weights",
    "conditional_mass_blend",
    "configure_cpu_threads",
    "d2_fit_weights",
    "exclusion_code",
    "fit_shared_carrier",
    "fit_fold_safe_carrier",
    "load_archived_anchor_replay",
    "load_validated_bytes",
    "load_validated_json",
    "load_validated_npy",
    "load_validated_npz",
    "make_stage_binding",
    "select_r10_device",
    "to_project_relative_posix",
    "transform_carrier",
    "validate_artifact_path",
    "verify_and_load_r07_cache",
    "verify_group_family_relation",
    "verify_r10_freeze",
    "verify_split_and_admission_r10",
    "WITHIN_GROUP_EDGES",
    "write_immutable_json",
    "write_immutable_npz",
]
