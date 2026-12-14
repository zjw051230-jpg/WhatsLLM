"""Frozen R08 contracts, safe artifact I/O, cache checks, and compute guards.

The module intentionally has no training side effects. Artifact paths are
validated before content is opened or hashed, and array formats are loaded
with NumPy's executable-object loading disabled.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import mmap
import os
import pathlib
import re
import stat
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.common import (
    FAMILY_MAP as _R07_FAMILY_MAP,
    LABELS as _R07_LABELS,
    LABEL_TO_IDX as _R07_LABEL_TO_IDX,
    NUM_CLASSES as _R07_NUM_CLASSES,
)


SCOPE_TAG = "LOCAL_RESEARCH_ONLY"
SUBMISSION_CLEARANCE = "NOT_SUBMISSION_CLEARED"
R06_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
R06_DEV_PROJECTION_SHA256 = "9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f"
R06_ADMISSION_MANIFEST_SHA256 = "b694267a165dd04d09ff88556621f8929b879a5703ce2b8ec8eab5f57490a169"
F3_DIAGNOSTICS_SHA256 = "a33ab97f825658b6dcec473091b3675ef74d6edcc971a219271aaf95c110c30b"
DESIGN_MEMO_SHA256 = "e2e82f585eeafa4a4007f073c46cbf27e09b102bcf1ee4dd5e7fbad30703b420"
BACKBONE_ORDER = (
    "modernbert-large",
    "deberta-v3-large",
    "qwen3-8b-base",
    "qwen3-14b-base",
)
DEPTH_LABELS = ("L50", "L75", "L100")
POOL_LABELS = ("mean", "std", "cls_last")
NUM_CLASSES = 18
DEFAULT_REGISTRY_PATH = pathlib.Path("research/NTL-R08/EXPERIMENT_REGISTRY.json")
DEFAULT_DIAGNOSTICS_PATH = pathlib.Path("research/NTL-R08/f3_layer_diagnostics.json")
DEFAULT_CACHE_DIR = pathlib.Path("runs/NTL-R07/frozen_embeddings_v2")

_BACKBONE_SPECS_DATA: dict[str, dict[str, Any]] = {
    "modernbert-large": {
        "width": 9216,
        "hidden": 1024,
        "layers": (14, 21, 28),
        "sha256_prefix": "0ba22191d2da",
        "sha256": "0ba22191d2daf86dac5d848bc138df3bfffd4df6e1715916feca76baeb803c2d",
    },
    "deberta-v3-large": {
        "width": 9216,
        "hidden": 1024,
        "layers": (12, 18, 24),
        "sha256_prefix": "3fba88dad1a1",
        "sha256": "3fba88dad1a11754ce095e901a27831123ddb71a5f08f3cfc9eb343d881aa373",
    },
    "qwen3-8b-base": {
        "width": 36864,
        "hidden": 4096,
        "layers": (18, 27, 36),
        "sha256_prefix": "d22890c90a3f",
        "sha256": "d22890c90a3f1f351f3e03af68b6a2b4db1b69e29b394a658653d948c244acce",
    },
    "qwen3-14b-base": {
        "width": 46080,
        "hidden": 5120,
        "layers": (20, 30, 40),
        "sha256_prefix": "c7bfc90d9a97",
        "sha256": "c7bfc90d9a97285207656ae07eab1bb65d00b0a7b914d16b9b5730473a9ea174",
    },
}
BACKBONE_SPECS: Mapping[str, Mapping[str, Any]] = MappingProxyType(
    {name: MappingProxyType(spec) for name, spec in _BACKBONE_SPECS_DATA.items()}
)

LABELS: tuple[str, ...] = tuple(_R07_LABELS)
LABEL_TO_IDX: Mapping[str, int] = MappingProxyType(dict(_R07_LABEL_TO_IDX))
FAMILY_MAP: Mapping[str, str] = MappingProxyType(dict(_R07_FAMILY_MAP))
if len(LABELS) != NUM_CLASSES or _R07_NUM_CLASSES != NUM_CLASSES or len(set(LABELS)) != NUM_CLASSES:
    raise RuntimeError("R07 canonical class order is not the frozen R08 18-class contract")
_EXPECTED_FAMILY_BY_PREFIX = {
    label: family
    for label in LABELS
    for prefix, family in (
        ("claude-", "anthropic"),
        ("gemini-", "google"),
        ("gpt-", "openai"),
        ("glm-", "zai"),
        ("kimi-", "moonshot"),
        ("qwen", "alibaba"),
    )
    if label.startswith(prefix)
}
if dict(FAMILY_MAP) != _EXPECTED_FAMILY_BY_PREFIX or set(LABEL_TO_IDX) != set(LABELS):
    raise RuntimeError("R07 label/family constants disagree with the R08 frozen contract")


@dataclass(frozen=True)
class ArtifactRole:
    """Suffix and project-relative root allowlist for one artifact lane."""

    suffixes: tuple[str, ...]
    roots: tuple[str, ...]


ALLOWED_ARTIFACT_ROLES: Mapping[str, ArtifactRole] = MappingProxyType(
    {
        "frozen_cache_npy": ArtifactRole((".npy",), ("runs/NTL-R07/frozen_embeddings_v2",)),
        "row_index_parquet": ArtifactRole((".parquet",), ("runs/NTL-R07/frozen_embeddings_v2",)),
        "split_csv": ArtifactRole((".csv",), ("research/NTL-R06/artifacts",)),
        "admission_json": ArtifactRole(
            (".json",), ("data/curated/NTL-R06", "data/curated/NTL-R05B-DATA01")
        ),
        "curated_parquet": ArtifactRole(
            (".parquet",), ("data/curated/NTL-R06", "data/curated/NTL-R05B-DATA01")
        ),
        "archived_oof_parquet": ArtifactRole((".parquet",), ("runs/NTL-R07",)),
        "archived_residual_artifact": ArtifactRole(
            (".npz", ".parquet"), ("runs/NTL-R07",)
        ),
        "r08_oof_parquet": ArtifactRole((".parquet",), ("runs/NTL-R08",)),
        "r08_residual_artifact": ArtifactRole(
            (".npz", ".parquet"), ("runs/NTL-R08",)
        ),
        "r08_fit_npz": ArtifactRole((".npz",), ("runs/NTL-R08",)),
        "r08_fit_safetensors": ArtifactRole((".safetensors",), ("runs/NTL-R08",)),
        "r08_manifest_json": ArtifactRole((".json",), ("runs/NTL-R08",)),
        "r08_registry_json": ArtifactRole(
            (".json",), ("research/NTL-R08", "runs/NTL-R08")
        ),
        "r08_diagnostics_json": ArtifactRole((".json",), ("research/NTL-R08",)),
        "r08_report_json": ArtifactRole(
            (".json",), ("research/NTL-R08", "runs/NTL-R08")
        ),
        "r08_design_memo": ArtifactRole((".md",), ("research/NTL-R08",)),
    }
)

_FORBIDDEN_SUBSTRINGS = ("holdout", "lockbox", "anyrouter", "quarantin")
_FORBIDDEN_COMPONENTS = {".config"}
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ACTIVE_THREADPOOL_LIMITER: Any = None


def _as_path(value: str | os.PathLike[str]) -> pathlib.Path:
    try:
        return pathlib.Path(value).expanduser()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid artifact path: {value!r}") from exc


def _project_root(project_root: str | os.PathLike[str]) -> pathlib.Path:
    root = _as_path(project_root)
    try:
        return root.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Project root does not exist: {root}") from exc


def _raw_contains_traversal(value: str | os.PathLike[str]) -> bool:
    raw = os.fspath(value).replace("\\", "/")
    return ".." in raw.split("/")


def _is_forbidden_path(path: pathlib.Path, raw_path: str | os.PathLike[str]) -> bool:
    raw = os.fspath(raw_path).replace("\\", "/").casefold()
    if any(part.casefold() in _FORBIDDEN_COMPONENTS for part in pathlib.PurePosixPath(raw).parts):
        return True
    if "/.config/" in f"/{raw.strip('/')}/".casefold():
        return True
    if pathlib.PurePosixPath(raw).name.casefold() == "train.csv":
        return True
    if raw.endswith("reproduction/data/official/train.csv"):
        return True
    components = [part.casefold() for part in path.parts]
    if any(any(token in component for token in _FORBIDDEN_SUBSTRINGS) for component in components):
        return True
    if any(component in _FORBIDDEN_COMPONENTS for component in components):
        return True
    if path.name.casefold() == "train.csv":
        return True
    return False


def _within(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _absolute_lexical(path: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(os.path.abspath(os.fspath(path)))


def _candidate_under_root_alias(
    raw: pathlib.Path,
    *,
    original_project_root: str | os.PathLike[str],
    canonical_project_root: pathlib.Path,
) -> pathlib.Path:
    """Translate an absolute path through a filesystem alias of project_root."""
    if not raw.is_absolute():
        return canonical_project_root / raw
    candidate = _absolute_lexical(raw)
    lexical_root = _absolute_lexical(_as_path(original_project_root))
    if _within(candidate, lexical_root):
        return canonical_project_root / candidate.relative_to(lexical_root)
    return candidate


def _root_candidates(
    role: str,
    project_root: pathlib.Path,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None,
) -> list[pathlib.Path]:
    roots = [project_root / pathlib.Path(relative) for relative in ALLOWED_ARTIFACT_ROLES[role].roots]
    for extra in extra_allowed_roots or ():
        item = _as_path(extra)
        roots.append(_absolute_lexical(item if item.is_absolute() else project_root / item))
    return roots


def _assert_no_symlinks_and_regular(
    candidate: pathlib.Path,
    anchor: pathlib.Path,
    *,
    require_exists: bool,
    final_directory: bool = False,
    allow_missing_parents: bool = False,
) -> None:
    """Walk each candidate component with lstat, never following symlinks."""
    try:
        relative = candidate.relative_to(anchor)
    except ValueError as exc:
        raise ValueError(f"Path is outside its allowlisted root: {candidate}") from exc
    current = anchor
    parts = relative.parts
    if not parts:
        raise ValueError(f"An artifact path must name a file: {candidate}")
    for index, part in enumerate(parts):
        current = current / part
        final = index == len(parts) - 1
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            if not require_exists and (final or allow_missing_parents):
                return
            raise ValueError(f"Artifact path does not exist: {current}")
        except OSError as exc:
            raise ValueError(f"Cannot inspect artifact path component {current}: {exc}") from exc
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"Symlinks are forbidden in artifact paths: {current}")
        if final:
            if final_directory and not stat.S_ISDIR(info.st_mode):
                raise ValueError(f"Allowlisted root is not a directory: {current}")
            if not final_directory and not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Artifact is not a regular file: {current}")
        elif not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Artifact parent is not a directory: {current}")


def _validate_artifact_path(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
    require_exists: bool = True,
    allow_missing_parents: bool = False,
) -> tuple[pathlib.Path, pathlib.Path]:
    if role not in ALLOWED_ARTIFACT_ROLES:
        raise ValueError(f"Unknown artifact role: {role!r}")
    raw = _as_path(path)
    if _raw_contains_traversal(path):
        raise ValueError(f"Path traversal is forbidden: {path}")
    root = _project_root(project_root)
    candidate = _absolute_lexical(
        _candidate_under_root_alias(
            raw,
            original_project_root=project_root,
            canonical_project_root=root,
        )
    )
    if _is_forbidden_path(candidate, path):
        raise ValueError(f"Protected artifact path is forbidden: {path}")
    suffix = candidate.suffix.casefold()
    if suffix not in ALLOWED_ARTIFACT_ROLES[role].suffixes:
        raise ValueError(
            f"Role {role!r} does not allow suffix {candidate.suffix!r}; "
            f"expected one of {ALLOWED_ARTIFACT_ROLES[role].suffixes}"
        )

    roots = _root_candidates(role, root, extra_allowed_roots)
    lexical_matches = [allowed for allowed in roots if _within(candidate, allowed)]
    if not lexical_matches:
        raise ValueError(f"Artifact path is outside allowlisted roots for {role!r}: {candidate}")
    allowed_root = max(lexical_matches, key=lambda item: len(item.parts))
    if _is_forbidden_path(allowed_root, allowed_root):
        raise ValueError(f"Protected allowlisted root is forbidden: {allowed_root}")

    # Check the project-relative or explicit extra root itself, then every
    # component below it. Path.resolve is used only after the no-symlink walk.
    if _within(allowed_root, root):
        _assert_no_symlinks_and_regular(
            allowed_root, root, require_exists=True, final_directory=True
        )
    else:
        filesystem_root = pathlib.Path(allowed_root.anchor)
        _assert_no_symlinks_and_regular(
            allowed_root, filesystem_root, require_exists=True, final_directory=True
        )
    _assert_no_symlinks_and_regular(
        candidate,
        allowed_root,
        require_exists=require_exists,
        allow_missing_parents=allow_missing_parents,
    )
    if require_exists:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Could not resolve artifact path: {candidate}") from exc
        resolved_root = allowed_root.resolve(strict=True)
        if not _within(resolved, resolved_root):
            raise ValueError(f"Resolved artifact path is outside allowlisted roots: {resolved}")
        return resolved, allowed_root
    return candidate, allowed_root


def validate_artifact_path(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> pathlib.Path:
    """Validate a path and its file type before any content open or hashing."""
    validated, _ = _validate_artifact_path(
        path,
        role,
        project_root=project_root,
        extra_allowed_roots=extra_allowed_roots,
        require_exists=True,
    )
    return validated


def _secure_open_from_root(candidate: pathlib.Path, allowed_root: pathlib.Path) -> int:
    flags_dir = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    flags_file = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    relative = candidate.relative_to(allowed_root)
    if not relative.parts:
        raise ValueError(f"An artifact path must name a file: {candidate}")
    directory_fd: int | None = None
    try:
        directory_fd = os.open(allowed_root, flags_dir)
        for part in relative.parts[:-1]:
            child_fd = os.open(part, flags_dir, dir_fd=directory_fd)
            os.close(directory_fd)
            directory_fd = child_fd
        fd = os.open(relative.parts[-1], flags_file, dir_fd=directory_fd)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError(f"Artifact is not a regular file: {candidate}")
        return fd
    except (TypeError, NotImplementedError):
        # Platforms without dir_fd support still get a final-component nofollow
        # open after the full lstat walk above.
        fd = os.open(candidate, flags_file)
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            os.close(fd)
            raise ValueError(f"Artifact is not a regular file: {candidate}")
        return fd
    finally:
        if directory_fd is not None:
            os.close(directory_fd)


def open_validated_regular_binary(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> BinaryIO:
    """Open a validated regular file without following its final symlink."""
    candidate, allowed_root = _validate_artifact_path(
        path,
        role,
        project_root=project_root,
        extra_allowed_roots=extra_allowed_roots,
        require_exists=True,
    )
    fd = _secure_open_from_root(candidate, allowed_root)
    try:
        return os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise


def _read_and_hash_stream(stream: BinaryIO) -> tuple[bytes, str]:
    digest = hashlib.sha256()
    chunks: list[bytes] = []
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
        chunks.append(chunk)
    return b"".join(chunks), digest.hexdigest()


def hash_and_read_bytes(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    expected_sha256: str | None = None,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> tuple[bytes, str]:
    """Read and hash bytes through one validated descriptor."""
    with open_validated_regular_binary(
        path, role, project_root=project_root, extra_allowed_roots=extra_allowed_roots
    ) as stream:
        data, digest = _read_and_hash_stream(stream)
    if expected_sha256 is not None and digest.casefold() != str(expected_sha256).casefold():
        raise ValueError(f"SHA-256 mismatch for {path}: {digest} != {expected_sha256}")
    return data, digest


def sha256_file(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> str:
    """Return a file digest through the same validated open path used by loaders."""
    with open_validated_regular_binary(
        path, role, project_root=project_root, extra_allowed_roots=extra_allowed_roots
    ) as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_validated_json(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    expected_sha256: str | None = None,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> Any:
    data, _ = hash_and_read_bytes(
        path,
        role,
        project_root=project_root,
        expected_sha256=expected_sha256,
        extra_allowed_roots=extra_allowed_roots,
    )
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON artifact {path}: {exc}") from exc


def _numeric_array(array: np.ndarray, *, artifact: str) -> np.ndarray:
    if array.dtype.hasobject or not (
        np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_)
    ):
        raise ValueError(f"{artifact} must contain a non-object numeric array")
    return array


def load_validated_npy(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    allow_pickle: bool = False,
    expected_sha256: str | None = None,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> np.ndarray:
    if allow_pickle is not False:
        raise ValueError("Validated NPY loading requires allow_pickle=False")
    data, _ = hash_and_read_bytes(
        path,
        role,
        project_root=project_root,
        expected_sha256=expected_sha256,
        extra_allowed_roots=extra_allowed_roots,
    )
    try:
        array = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Invalid NPY artifact {path}: {exc}") from exc
    return _numeric_array(np.asarray(array), artifact=str(path))


def load_validated_npz(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    allow_pickle: bool = False,
    expected_sha256: str | None = None,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> dict[str, np.ndarray]:
    if allow_pickle is not False:
        raise ValueError("Validated NPZ loading requires allow_pickle=False")
    data, _ = hash_and_read_bytes(
        path,
        role,
        project_root=project_root,
        expected_sha256=expected_sha256,
        extra_allowed_roots=extra_allowed_roots,
    )
    result: dict[str, np.ndarray] = {}
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            for key in archive.files:
                value = np.asarray(archive[key])
                if value.dtype.hasobject:
                    raise ValueError(f"NPZ entry {key!r} contains an object dtype")
                result[str(key)] = value.copy()
    except Exception as exc:
        raise ValueError(f"Invalid NPZ artifact {path}: {exc}") from exc
    return result


def load_validated_parquet(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    expected_sha256: str | None = None,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> pd.DataFrame:
    data, _ = hash_and_read_bytes(
        path,
        role,
        project_root=project_root,
        expected_sha256=expected_sha256,
        extra_allowed_roots=extra_allowed_roots,
    )
    try:
        return pd.read_parquet(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Invalid Parquet artifact {path}: {exc}") from exc


def validate_manifest_entries(
    manifest_dict: Mapping[str, Any],
    *,
    project_root: str | os.PathLike[str],
    role_map: Mapping[str, str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> list[pathlib.Path]:
    """Validate every path-bearing manifest field before callers consume entries."""
    if not isinstance(manifest_dict, Mapping):
        raise ValueError("Manifest must be a mapping")
    entries: list[tuple[str, Any, str | None, str | None]] = []

    def visit(
        value: Any,
        key_path: tuple[str, ...] = (),
        logical_name: str | None = None,
    ) -> None:
        if isinstance(value, Mapping):
            explicit_role = value.get("role")
            local_name = value.get("name") or value.get("artifact") or value.get("id") or logical_name
            for key, child in value.items():
                key_text = str(key)
                is_path_key = key_text.casefold() in {"path", "relative_path", "artifact_path"} or key_text.casefold().endswith("_path")
                if is_path_key:
                    entries.append(
                        (
                            ".".join((*key_path, key_text)),
                            child,
                            str(explicit_role) if explicit_role else None,
                            str(local_name) if local_name is not None else None,
                        )
                    )
                else:
                    visit(child, (*key_path, key_text), str(local_name or key_text))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, (*key_path, str(index)), logical_name)

    visit(manifest_dict)
    validated: list[pathlib.Path] = []
    for key_path, entry_path, explicit_role, logical_name in entries:
        if not isinstance(entry_path, (str, os.PathLike)) or not os.fspath(entry_path):
            raise ValueError(f"Manifest path entry {key_path!r} must be a non-empty path")
        role = (
            explicit_role
            or role_map.get(key_path)
            or role_map.get(str(entry_path))
            or role_map.get(key_path.rsplit(".", 1)[-1])
            or (role_map.get(logical_name) if logical_name is not None else None)
        )
        if role is None:
            # Common manifests key their records by a logical artifact name.
            logical = key_path.split(".")[-2] if "." in key_path else key_path
            role = role_map.get(logical) or role_map.get("default")
        if role is None:
            raise ValueError(f"Manifest path entry {key_path!r} has no registered artifact role")
        validated.append(
            validate_artifact_path(
                entry_path,
                role,
                project_root=project_root,
                extra_allowed_roots=extra_allowed_roots,
            )
        )
    return validated


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return FrozenDict({str(key): _freeze_json(child) for key, child in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_json(child) for child in value)
    return value


class FrozenDict(dict):
    """A dict-compatible immutable container for frozen JSON configuration."""

    __slots__ = ()

    @staticmethod
    def _immutable(*args: Any, **kwargs: Any) -> None:
        raise TypeError("FrozenDict is immutable")

    __setitem__ = _immutable
    __delitem__ = _immutable
    clear = _immutable
    pop = _immutable
    popitem = _immutable
    setdefault = _immutable
    update = _immutable
    __ior__ = _immutable


def _expect_mapping(value: Any, *, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{description} must be an object")
    return value


def _verify_registry_contract(registry: Mapping[str, Any]) -> None:
    required = {
        "schema_version",
        "experiment",
        "scope_tag",
        "submission_clearance",
        "design_memo_path",
        "design_memo_sha256",
        "f3_diagnostics_path",
        "f3_diagnostics_sha256",
        "split_contract",
        "backbone_order",
        "cache_expected",
    }
    missing = sorted(required - set(registry))
    if missing:
        raise ValueError(f"Frozen registry is missing required fields: {missing}")
    expected_scalars = {
        "schema_version": "ntl_r08_registry_v1",
        "experiment": "NTL-R08",
        "scope_tag": SCOPE_TAG,
        "submission_clearance": SUBMISSION_CLEARANCE,
        "design_memo_path": "research/NTL-R08/R08_DESIGN_MEMO.md",
        "design_memo_sha256": DESIGN_MEMO_SHA256,
        "f3_diagnostics_path": "research/NTL-R08/f3_layer_diagnostics.json",
        "f3_diagnostics_sha256": F3_DIAGNOSTICS_SHA256,
    }
    for key, expected in expected_scalars.items():
        if registry.get(key) != expected:
            raise ValueError(f"Frozen registry field {key!r} mismatch: {registry.get(key)!r}")
    split = _expect_mapping(registry.get("split_contract"), description="split_contract")
    if split.get("r06_split_sha256") != R06_SPLIT_SHA256:
        raise ValueError("Frozen registry R06 split digest mismatch")
    if int(split.get("dev_prompts", -1)) != 50 or int(split.get("classes", -1)) != NUM_CLASSES:
        raise ValueError("Frozen registry Dev prompt/class counts mismatch")
    if int(split.get("dev_rows", -1)) != 900 or int(split.get("folds", -1)) != 5:
        raise ValueError("Frozen registry Dev row/fold counts mismatch")
    if tuple(split.get("admitted_external_pools", ())) != ("P1", "P2"):
        raise ValueError("Frozen registry admitted pool order mismatch")
    if (
        int(split.get("p1_rows", -1)) != 2466
        or int(split.get("p2_rows", -1)) != 767
        or int(split.get("total_cached_rows", -1)) != 4133
    ):
        raise ValueError("Frozen registry external/cache row counts mismatch")
    if tuple(registry.get("backbone_order", ())) != BACKBONE_ORDER:
        raise ValueError("Frozen registry backbone order mismatch")
    cache_expected = _expect_mapping(registry.get("cache_expected"), description="cache_expected")
    if set(cache_expected) != set(BACKBONE_ORDER):
        raise ValueError("Frozen registry cache backbone set mismatch")
    for name in BACKBONE_ORDER:
        item = _expect_mapping(cache_expected[name], description=f"cache_expected[{name}]")
        frozen = BACKBONE_SPECS[name]
        for key in ("width", "hidden"):
            if int(item.get(key, -1)) != int(frozen[key]):
                raise ValueError(f"Frozen registry {name} {key} mismatch")
        if tuple(item.get("layers", ())) != tuple(frozen["layers"]):
            raise ValueError(f"Frozen registry {name} layer indices mismatch")
        if str(item.get("sha256_prefix", "")).casefold() != str(frozen["sha256_prefix"]).casefold():
            raise ValueError(f"Frozen registry {name} cache SHA prefix mismatch")


def load_frozen_registry(
    path: str | os.PathLike[str] = DEFAULT_REGISTRY_PATH,
    *,
    project_root: str | os.PathLike[str] = ".",
) -> tuple[Mapping[str, Any], str]:
    """Load the pinned R08 registry and verify the memo/F3 files it names."""
    data, registry_sha = hash_and_read_bytes(
        path, "r08_registry_json", project_root=project_root
    )
    try:
        parsed = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid frozen registry {path}: {exc}") from exc
    registry = _expect_mapping(parsed, description="frozen registry")
    _verify_registry_contract(registry)
    root = _project_root(project_root)
    memo_digest = sha256_file(
        root / str(registry["design_memo_path"]),
        "r08_design_memo",
        project_root=root,
    )
    if memo_digest != DESIGN_MEMO_SHA256:
        raise ValueError(f"Design memo SHA-256 mismatch: {memo_digest}")
    f3_digest = sha256_file(
        root / str(registry["f3_diagnostics_path"]),
        "r08_diagnostics_json",
        project_root=root,
    )
    if f3_digest != F3_DIAGNOSTICS_SHA256:
        raise ValueError(f"F3 diagnostics SHA-256 mismatch: {f3_digest}")
    return _freeze_json(dict(registry)), registry_sha


def _validate_sha256(value: Any, *, source: str) -> str:
    digest = str(value or "")
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError(f"Invalid SHA-256 digest in {source}")
    return digest.casefold()


def load_f3_cache_audit(
    path: str | os.PathLike[str] = DEFAULT_DIAGNOSTICS_PATH,
    *,
    project_root: str | os.PathLike[str],
    expected_sha256: str | None = F3_DIAGNOSTICS_SHA256,
) -> dict[str, str]:
    """Verify F3 diagnostics and return exact cache file digests by filename."""
    data, digest = hash_and_read_bytes(
        path,
        "r08_diagnostics_json",
        project_root=project_root,
        expected_sha256=expected_sha256,
    )
    try:
        diagnostics = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid F3 diagnostics JSON {path}: {exc}") from exc
    diagnostics = _expect_mapping(diagnostics, description="F3 diagnostics")
    audit = _expect_mapping(diagnostics.get("cache_audit"), description="cache_audit")
    if int(audit.get("row_index_rows", -1)) != 4133:
        raise ValueError("F3 cache audit row count mismatch")
    result = {"row_index.parquet": _validate_sha256(audit.get("row_index_sha256"), source="row_index")}
    backbones = _expect_mapping(audit.get("backbones"), description="cache_audit.backbones")
    if set(backbones) != set(BACKBONE_ORDER):
        raise ValueError("F3 cache audit backbone set mismatch")
    for name in BACKBONE_ORDER:
        item = _expect_mapping(backbones[name], description=f"cache_audit.backbones[{name}]")
        shape = tuple(item.get("shape", ()))
        expected_shape = (4133, int(BACKBONE_SPECS[name]["width"]))
        if shape != expected_shape or str(item.get("dtype", "")).casefold() != "float32":
            raise ValueError(f"F3 cache audit shape/dtype mismatch for {name}")
        full_digest = _validate_sha256(item.get("sha256"), source=name)
        if not full_digest.startswith(str(BACKBONE_SPECS[name]["sha256_prefix"])):
            raise ValueError(f"F3 cache audit SHA prefix mismatch for {name}")
        result[f"{name}.npy"] = full_digest
    if digest != F3_DIAGNOSTICS_SHA256 and expected_sha256 == F3_DIAGNOSTICS_SHA256:
        raise ValueError("F3 diagnostics digest did not match the frozen contract")
    return result


def _manifest_artifact_records(manifest: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    records = manifest.get("artifacts")
    if not isinstance(records, list):
        raise ValueError("Admission manifest has no artifacts list")
    result: dict[str, Mapping[str, Any]] = {}
    for record in records:
        if not isinstance(record, Mapping) or not record.get("name"):
            raise ValueError("Admission manifest has an invalid artifact entry")
        name = str(record["name"]).upper()
        if name in result:
            raise ValueError(f"Admission manifest duplicates artifact {name}")
        result[name] = record
    if set(result) != {"P1", "P2"}:
        raise ValueError("Admission manifest must contain exactly P1 and P2")
    return result


def _canonical_identity_frame(frame: pd.DataFrame, *, source: str) -> pd.DataFrame:
    if frame.columns.duplicated().any():
        raise ValueError(f"{source} contains duplicate columns")
    label_col = "model" if "model" in frame.columns else "label" if "label" in frame.columns else None
    if label_col is None or not {"id", "prompt_id"}.issubset(frame.columns):
        raise ValueError(f"{source} must contain id, prompt_id, and model/label")
    result = frame.copy()
    result["id"] = result["id"].astype("string")
    result["prompt_id"] = result["prompt_id"].astype("string")
    result["label"] = result[label_col].astype("string")
    if result[["id", "prompt_id", "label"]].isna().any().any():
        raise ValueError(f"{source} contains missing identity fields")
    if result["id"].duplicated().any():
        raise ValueError(f"{source} contains duplicate IDs")
    if not set(result["label"].astype(str)).issubset(set(LABELS)):
        raise ValueError(f"{source} contains noncanonical labels")
    return result


def _fold_column(frame: pd.DataFrame) -> str | None:
    return next((name for name in ("r06_dev_fold", "fold", "dev_fold") if name in frame.columns), None)


def _check_dev_split_csv(split_bytes: bytes, dev: pd.DataFrame) -> None:
    try:
        split = pd.read_csv(io.BytesIO(split_bytes), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise ValueError(f"Could not parse frozen R06 split assignments: {exc}") from exc
    if split.columns.duplicated().any() or not {"id", "prompt_id"}.issubset(split.columns):
        raise ValueError("Frozen R06 split assignments have an invalid identity schema")
    fold_col = _fold_column(split)
    if fold_col is None:
        raise ValueError("Frozen R06 split assignments have no fold column")
    folds = pd.to_numeric(split[fold_col], errors="coerce")
    dev_rows = split.loc[folds.between(0, 4), ["id", "prompt_id", fold_col]].copy()
    dev_rows["id"] = dev_rows["id"].astype(str)
    dev_rows["prompt_id"] = dev_rows["prompt_id"].astype(str)
    dev_rows["fold"] = pd.to_numeric(dev_rows[fold_col], errors="raise").astype(int)
    dev_expected = dev[["id", "prompt_id", "r06_dev_fold"]].copy()
    dev_expected["id"] = dev_expected["id"].astype(str)
    dev_expected["prompt_id"] = dev_expected["prompt_id"].astype(str)
    dev_expected["fold"] = pd.to_numeric(dev_expected["r06_dev_fold"], errors="raise").astype(int)
    if len(dev_rows) != 900 or dev_rows["id"].duplicated().any():
        raise ValueError("Frozen R06 split assignments do not contain 900 unique Dev IDs")
    if len(dev_rows["prompt_id"].unique()) != 50 or not dev_rows["fold"].value_counts().sort_index().eq(180).all():
        raise ValueError("Frozen R06 split assignments have invalid Dev prompt/fold counts")
    left = dev_rows[["id", "prompt_id", "fold"]].sort_values("id").reset_index(drop=True)
    right = dev_expected[["id", "prompt_id", "fold"]].sort_values("id").reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("Dev projection IDs, prompt IDs, or folds disagree with the frozen split")


def verify_split_and_admission(
    project_root: str | os.PathLike[str] = ".",
) -> dict[str, pd.DataFrame]:
    """Verify R06 Dev split and admitted P1/P2 identity, labels, and source lineage."""
    root = _project_root(project_root)
    split_path = root / "research/NTL-R06/artifacts/r06_split_assignments.csv"
    split_bytes, split_digest = hash_and_read_bytes(
        split_path,
        "split_csv",
        project_root=root,
        expected_sha256=R06_SPLIT_SHA256,
    )

    admission_path = root / "data/curated/NTL-R06/admission_manifest_r06_p1_p2.json"
    manifest = load_validated_json(
        admission_path,
        "admission_json",
        project_root=root,
        expected_sha256=R06_ADMISSION_MANIFEST_SHA256,
    )
    manifest = _expect_mapping(manifest, description="P1/P2 admission manifest")
    if manifest.get("admission_status") != "ADMITTED_LOCAL_RESEARCH_ONLY":
        raise ValueError("P1/P2 admission manifest is not locally admitted")
    if manifest.get("competition_submission_scope_status") != SUBMISSION_CLEARANCE:
        raise ValueError("P1/P2 admission manifest submission scope mismatch")
    records = _manifest_artifact_records(manifest)

    expected_paths = {
        "P1": "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet",
        "P2": "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet",
    }
    paths: dict[str, pathlib.Path] = {}
    for name, expected_path in expected_paths.items():
        record = records[name]
        if str(record.get("path", record.get("source_path", ""))) != expected_path:
            raise ValueError(f"Admission manifest path mismatch for {name}")
        paths[name] = validate_artifact_path(
            expected_path, "curated_parquet", project_root=root
        )

    dev_path = root / "data/curated/NTL-R06/r06_dev50_projection.parquet"
    dev_bytes, _ = hash_and_read_bytes(
        dev_path,
        "curated_parquet",
        project_root=root,
        expected_sha256=R06_DEV_PROJECTION_SHA256,
    )
    try:
        dev = pd.read_parquet(io.BytesIO(dev_bytes))
    except Exception as exc:
        raise ValueError(f"Invalid R06 Dev projection {dev_path}: {exc}") from exc
    if len(dev) != 900 or "r06_dev_fold" not in dev.columns:
        raise ValueError("R06 Dev projection must contain 900 rows and r06_dev_fold")
    dev = _canonical_identity_frame(dev, source="R06 Dev projection")
    dev["r06_dev_fold"] = pd.to_numeric(dev["r06_dev_fold"], errors="raise").astype(int)
    if set(dev["r06_dev_fold"].unique()) != {0, 1, 2, 3, 4}:
        raise ValueError("R06 Dev projection does not contain folds 0 through 4")
    if not dev["r06_dev_fold"].value_counts().sort_index().eq(180).all():
        raise ValueError("R06 Dev projection does not contain 180 rows per fold")
    if dev["prompt_id"].nunique() != 50 or not dev["prompt_id"].value_counts().eq(18).all():
        raise ValueError("R06 Dev projection does not contain 50 prompts × 18 classes")
    if not dev["label"].value_counts().reindex(LABELS, fill_value=0).eq(50).all():
        raise ValueError("R06 Dev projection canonical label counts are invalid")
    if "model" in dev.columns and not np.array_equal(dev["label"].astype(str), dev["model"].astype(str)):
        raise ValueError("R06 Dev projection model labels were tampered")
    dev["source"] = "official"
    dev["source_group"] = "official"
    dev["prompt_key"] = "dev::" + dev["prompt_id"].astype(str)
    _check_dev_split_csv(split_bytes, dev)

    loaded: dict[str, pd.DataFrame] = {}
    expected_counts = {"P1": (2466, 137), "P2": (767, 69)}
    for name in ("P1", "P2"):
        record = records[name]
        expected_rows, expected_prompts = expected_counts[name]
        digest = _validate_sha256(record.get("sha256"), source=f"admission {name}")
        frame = load_validated_parquet(
            paths[name],
            "curated_parquet",
            project_root=root,
            expected_sha256=digest,
        )
        normalized = _canonical_identity_frame(frame, source=name)
        if len(normalized) != expected_rows or normalized["prompt_id"].nunique() != expected_prompts:
            raise ValueError(f"Admitted {name} row/prompt counts are invalid")
        if "admitted_rows" in record and int(record["admitted_rows"]) != expected_rows:
            raise ValueError(f"Admission manifest row count mismatch for {name}")
        if "admitted_prompt_groups" in record and int(record["admitted_prompt_groups"]) != expected_prompts:
            raise ValueError(f"Admission manifest prompt count mismatch for {name}")
        class_counts = record.get("per_class_counts")
        if isinstance(class_counts, Mapping):
            actual_counts = normalized["label"].astype(str).value_counts().to_dict()
            if {label: int(actual_counts.get(label, 0)) for label in LABELS} != {
                label: int(class_counts.get(label, 0)) for label in LABELS
            }:
                raise ValueError(f"Admitted {name} class labels/counts disagree with its manifest")
        normalized["source"] = name.casefold()
        normalized["source_group"] = name.casefold()
        normalized["prompt_key"] = name.casefold() + "::" + normalized["prompt_id"].astype(str)
        if "text" in frame.columns:
            normalized["text"] = frame["text"].to_numpy()
        normalized["model"] = normalized["label"].astype(str)
        loaded[name.casefold()] = normalized

    dev["model"] = dev["label"].astype(str)
    all_ids = pd.concat([dev["id"], loaded["p1"]["id"], loaded["p2"]["id"]], ignore_index=True)
    if all_ids.duplicated().any():
        raise ValueError("Dev/P1/P2 contain duplicate IDs across sources")
    if split_digest != R06_SPLIT_SHA256:
        raise ValueError("Frozen R06 split digest mismatch")
    return {"dev": dev.reset_index(drop=True), "p1": loaded["p1"].reset_index(drop=True), "p2": loaded["p2"].reset_index(drop=True)}


def _expected_digests(expected_audit: Mapping[str, Any]) -> dict[str, str]:
    if not isinstance(expected_audit, Mapping):
        raise ValueError("expected_audit must be a mapping")
    result: dict[str, str] = {}
    row_digest = expected_audit.get("row_index.parquet") or expected_audit.get("row_index_sha256")
    if row_digest is not None:
        result["row_index.parquet"] = _validate_sha256(row_digest, source="expected row_index")
    backbones = expected_audit.get("backbones")
    for name in BACKBONE_ORDER:
        digest = expected_audit.get(f"{name}.npy")
        if digest is None and isinstance(backbones, Mapping) and isinstance(backbones.get(name), Mapping):
            digest = backbones[name].get("sha256")
        if digest is not None:
            result[f"{name}.npy"] = _validate_sha256(digest, source=f"expected {name}")
    missing = {"row_index.parquet", *(f"{name}.npy" for name in BACKBONE_ORDER)} - set(result)
    if missing:
        raise ValueError(f"Expected cache audit is missing digests: {sorted(missing)}")
    return result


def _source_normalize(value: Any) -> str:
    source = str(value).strip().casefold().replace(" ", "_")
    if source in {"official", "dev", "dev50", "official_dev", "official_dev50"}:
        return "official"
    if source in {"p1", "candidate", "external_p1"}:
        return "p1"
    if source in {"p2", "incomplete_pool", "external_p2"}:
        return "p2"
    return source


def _canonical_source_frame(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    normalized = _canonical_identity_frame(frame, source=source)
    source_col = "source_group" if "source_group" in normalized.columns else "source" if "source" in normalized.columns else None
    if source_col is not None:
        sources = normalized[source_col].map(_source_normalize)
        if not sources.eq(source).all():
            raise ValueError(f"{source} reference rows contain a mismatched source_group")
    else:
        sources = pd.Series(source, index=normalized.index, dtype="string")
    prompt_prefix = "dev" if source == "official" else source
    expected_prompt_key = prompt_prefix + "::" + normalized["prompt_id"].astype(str)
    if "prompt_key" in normalized.columns:
        found_prompt_keys = normalized["prompt_key"].astype("string")
        bare_prompt_ids = normalized["prompt_id"].astype(str)
        if not (found_prompt_keys.eq(expected_prompt_key) | found_prompt_keys.eq(bare_prompt_ids)).all():
            raise ValueError(f"{source} reference prompt_key disagrees with prompt_id")
    fold_col = _fold_column(normalized)
    if fold_col is None:
        if source == "official":
            raise ValueError("Official reference rows have no fold column")
        normalized["fold"] = -1
    else:
        values = pd.to_numeric(normalized[fold_col], errors="coerce")
        if source == "official" and values.isna().any():
            raise ValueError("Official reference rows contain missing folds")
        normalized["fold"] = values.fillna(-1).astype(int)
    if source != "official" and (normalized["fold"] != -1).any():
        raise ValueError(f"{source} reference rows must use fold -1")
    normalized["source_group"] = source
    normalized["prompt_key"] = expected_prompt_key
    normalized["row_pool"] = {"official": "official_dev", "p1": "P1", "p2": "P2"}[source]
    return normalized[["id", "prompt_id", "label", "source_group", "prompt_key", "fold", "row_pool"]]


def _cache_identity_frame(row_index: pd.DataFrame, expected: pd.DataFrame) -> pd.DataFrame:
    """Verify producer/enriched row-index columns and attach trusted identity."""
    if row_index.columns.duplicated().any() or "id" not in row_index.columns:
        raise ValueError("Cache row index must contain unique columns and an id column")
    model_cols = [name for name in ("model", "label") if name in row_index.columns]
    source_cols = [name for name in ("source_group", "source") if name in row_index.columns]
    if not model_cols or not source_cols:
        raise ValueError("Cache row index must contain model/label and source_group/source")
    if not ({"prompt_key", "prompt_id"} & set(row_index.columns)):
        raise ValueError("Cache row index must contain prompt_key or prompt_id")

    actual_ids = row_index["id"].astype("string")
    if actual_ids.isna().any() or actual_ids.duplicated().any():
        raise ValueError("Cache row index contains missing or duplicate IDs")
    expected_ids = expected["id"].astype("string")
    if expected_ids.isna().any() or expected_ids.duplicated().any():
        raise ValueError("Reference Dev/P1/P2 rows contain missing or duplicate IDs")
    if len(actual_ids) != len(expected_ids) or set(actual_ids.astype(str)) != set(expected_ids.astype(str)):
        raise ValueError("Cache row index has missing or extra IDs against Dev/P1/P2")

    aligned = (
        expected.assign(id=expected_ids)
        .set_index("id", drop=False)
        .loc[actual_ids.astype(str).tolist()]
        .reset_index(drop=True)
    )
    for model_col in model_cols:
        actual_models = row_index[model_col].astype("string").reset_index(drop=True)
        if actual_models.isna().any() or not actual_models.astype(str).equals(aligned["label"].astype(str)):
            raise ValueError("Cache row index model labels mismatch against Dev/P1/P2")
    for source_col in source_cols:
        actual_sources = row_index[source_col].map(_source_normalize).reset_index(drop=True)
        if actual_sources.isna().any() or not actual_sources.astype(str).equals(aligned["source_group"].astype(str)):
            raise ValueError("Cache row index source_group mismatch against Dev/P1/P2")

    if "prompt_id" in row_index.columns:
        actual_prompt_ids = row_index["prompt_id"].astype("string").reset_index(drop=True)
        if actual_prompt_ids.isna().any() or not actual_prompt_ids.astype(str).equals(aligned["prompt_id"].astype(str)):
            raise ValueError("Cache row index prompt_id mismatch against Dev/P1/P2")
    if "prompt_key" in row_index.columns:
        actual_keys = row_index["prompt_key"].astype("string").reset_index(drop=True)
        allowed_keys = aligned["prompt_key"].astype(str)
        allowed_bare_ids = aligned["prompt_id"].astype(str)
        key_matches = actual_keys.eq(allowed_keys) | actual_keys.eq(allowed_bare_ids)
        if actual_keys.isna().any() or not key_matches.all():
            raise ValueError("Cache row index prompt_key mismatch against Dev/P1/P2")

    fold_cols = [name for name in ("r06_dev_fold", "fold", "dev_fold") if name in row_index.columns]
    for fold_col in fold_cols:
        raw_folds = row_index[fold_col]
        actual_folds = (
            pd.to_numeric(raw_folds, errors="coerce")
            .fillna(-1)
            .astype(int)
            .reset_index(drop=True)
        )
        if (raw_folds.notna().to_numpy() & pd.to_numeric(raw_folds, errors="coerce").isna().to_numpy()).any():
            raise ValueError("Cache row index fold column contains invalid values")
        if not actual_folds.eq(aligned["fold"].astype(int)).all():
            raise ValueError("Cache row index fold mismatch against verified split")
    if "row_pool" in row_index.columns:
        actual_pools = row_index["row_pool"].astype("string").reset_index(drop=True)
        if actual_pools.isna().any() or not actual_pools.astype(str).equals(aligned["row_pool"].astype(str)):
            raise ValueError("Cache row index row_pool mismatch against Dev/P1/P2")

    enriched = row_index.copy()
    enriched["prompt_id"] = aligned["prompt_id"].astype(str).to_numpy()
    enriched["fold"] = aligned["fold"].astype(int).to_numpy()
    enriched["row_pool"] = aligned["row_pool"].astype(str).to_numpy()
    return enriched


def _reference_identity_frame(reference_data: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    if not {"dev", "p1", "p2"}.issubset(reference_data):
        raise ValueError("Reference data must contain dev, p1, and p2 frames")
    pieces = [
        _canonical_source_frame(reference_data["dev"], "official"),
        _canonical_source_frame(reference_data["p1"], "p1"),
        _canonical_source_frame(reference_data["p2"], "p2"),
    ]
    result = pd.concat(pieces, ignore_index=True)
    if result["id"].duplicated().any():
        raise ValueError("Reference Dev/P1/P2 rows contain duplicate IDs")
    return result


def _compare_identity_tables(actual: pd.DataFrame, expected: pd.DataFrame) -> None:
    for name, frame in (("cache row index", actual), ("reference rows", expected)):
        if frame["id"].isna().any() or frame["id"].duplicated().any():
            raise ValueError(f"{name} contains missing or duplicate IDs")
    if len(actual) != len(expected):
        raise ValueError(f"Cache identity row count mismatch: {len(actual)} != {len(expected)}")
    left = actual.sort_values("id").reset_index(drop=True)
    right = expected.sort_values("id").reset_index(drop=True)
    for column in ("id", "prompt_id", "label", "source_group", "fold", "row_pool"):
        if not np.array_equal(left[column].astype(str).to_numpy(), right[column].astype(str).to_numpy()):
            raise ValueError(f"Cache identity mismatch in {column}")


def _load_npy_from_stream(stream: BinaryIO, *, mmap_mode: str | None, source: str) -> np.ndarray:
    stream.seek(0)
    if mmap_mode is None:
        value = np.load(stream, allow_pickle=False)
        return _numeric_array(np.asarray(value), artifact=source)
    if mmap_mode != "r":
        raise ValueError("Validated cache mmap_mode supports read-only 'r' mappings")
    try:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version in ((2, 0), (3, 0)):
            # NPY 3.0 uses the same four-byte header length as 2.0, with UTF-8
            # header text; dtype/shape headers emitted by NumPy remain ASCII.
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError(f"Unsupported NPY file version: {version}")
    except Exception as exc:
        raise ValueError(f"Invalid NPY header in {source}: {exc}") from exc
    dtype = np.dtype(dtype)
    if dtype.hasobject or not np.issubdtype(dtype, np.number):
        raise ValueError(f"{source} must contain a numeric non-object array")
    data_offset = stream.tell()
    mapping = mmap.mmap(stream.fileno(), length=0, access=mmap.ACCESS_READ)
    return np.ndarray(
        shape=shape,
        dtype=dtype,
        buffer=mapping,
        offset=data_offset,
        order="F" if fortran_order else "C",
    )


def _load_cache_array(
    path: pathlib.Path,
    *,
    project_root: pathlib.Path,
    expected_sha256: str | None,
    mmap_mode: str | None,
) -> tuple[np.ndarray, str]:
    with open_validated_regular_binary(path, "frozen_cache_npy", project_root=project_root) as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
        actual = digest.hexdigest()
        if expected_sha256 is not None and actual != expected_sha256.casefold():
            raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected_sha256}")
        array = _load_npy_from_stream(stream, mmap_mode=mmap_mode, source=str(path))
    return array, actual


def verify_and_load_frozen_cache(
    cache_dir: str | os.PathLike[str] = DEFAULT_CACHE_DIR,
    *,
    project_root: str | os.PathLike[str],
    expected_audit: Mapping[str, Any] | None = None,
    backbones: Sequence[str] = BACKBONE_ORDER,
    verify_sha256: bool = True,
    mmap_mode: str | None = None,
    expected_row_count: int = 4133,
    reference_data: Mapping[str, pd.DataFrame] | None = None,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> dict[str, Any]:
    """Validate and load the frozen row index and requested nine-block arrays."""
    root = _project_root(project_root)
    requested = tuple(backbones)
    if not requested or len(set(requested)) != len(requested) or any(name not in BACKBONE_SPECS for name in requested):
        raise ValueError("Requested backbone list is empty, duplicated, or unknown")
    cache_path = _as_path(cache_dir)
    if cache_path.is_absolute():
        raw_project_root = _absolute_lexical(_as_path(project_root))
        lexical_cache_path = _absolute_lexical(cache_path)
        if _within(lexical_cache_path, raw_project_root):
            cache_path = root / lexical_cache_path.relative_to(raw_project_root)
    else:
        cache_path = root / cache_path
    row_path = cache_path / "row_index.parquet"
    array_paths = {name: cache_path / f"{name}.npy" for name in requested}

    # Resolve every path and suffix before opening or hashing any cache content.
    validated_row_path = validate_artifact_path(
        row_path,
        "row_index_parquet",
        project_root=root,
        extra_allowed_roots=extra_allowed_roots,
    )
    validated_arrays = {
        name: validate_artifact_path(
            path,
            "frozen_cache_npy",
            project_root=root,
            extra_allowed_roots=extra_allowed_roots,
        )
        for name, path in array_paths.items()
    }

    if expected_audit is None:
        expected_audit = load_f3_cache_audit(project_root=root)
    expected_digests = _expected_digests(expected_audit)
    row_bytes, row_digest = hash_and_read_bytes(
        validated_row_path,
        "row_index_parquet",
        project_root=root,
        expected_sha256=expected_digests["row_index.parquet"] if verify_sha256 else None,
        extra_allowed_roots=extra_allowed_roots,
    )
    try:
        row_index = pd.read_parquet(io.BytesIO(row_bytes))
    except Exception as exc:
        raise ValueError(f"Invalid frozen row index {validated_row_path}: {exc}") from exc
    references = reference_data if reference_data is not None else verify_split_and_admission(root)
    expected_identity = _reference_identity_frame(references)
    row_index = _cache_identity_frame(row_index, expected_identity)
    if len(row_index) != int(expected_row_count):
        raise ValueError(f"Frozen cache row count mismatch: {len(row_index)} != {expected_row_count}")
    if expected_row_count == 4133:
        row_pools = row_index["row_pool"].value_counts().to_dict()
        if row_pools != {"official_dev": 900, "P1": 2466, "P2": 767}:
            raise ValueError("Production cache row-pool counts are invalid")

    arrays: dict[str, np.ndarray] = {}
    digests = {"row_index.parquet": row_digest}
    for name in requested:
        array, digest = _load_cache_array(
            validated_arrays[name],
            project_root=root,
            expected_sha256=expected_digests[f"{name}.npy"] if verify_sha256 else None,
            mmap_mode=mmap_mode,
        )
        spec = BACKBONE_SPECS[name]
        expected_shape = (int(expected_row_count), int(spec["width"]))
        if array.shape != expected_shape:
            raise ValueError(f"{name} cache shape mismatch: {array.shape} != {expected_shape}")
        if array.dtype != np.dtype(np.float32):
            raise ValueError(f"{name} cache dtype must be float32, got {array.dtype}")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} cache contains NaN or Inf")
        arrays[name] = array
        digests[f"{name}.npy"] = digest
    return {"row_index": row_index, "arrays": arrays, "sha256": digests}


def _backbone_spec(backbone: str) -> Mapping[str, Any]:
    try:
        return BACKBONE_SPECS[backbone]
    except KeyError as exc:
        raise ValueError(f"Unknown R08 backbone: {backbone!r}") from exc


def slice_backbone_block(
    array: np.ndarray,
    backbone: str,
    depth_idx: int,
    pool_idx: int,
) -> np.ndarray:
    """Return a view of one lossless depth/pool block in the frozen cache."""
    spec = _backbone_spec(backbone)
    if depth_idx not in (0, 1, 2) or pool_idx not in (0, 1, 2):
        raise ValueError("depth_idx and pool_idx must each be 0, 1, or 2")
    values = np.asarray(array)
    width = int(spec["width"])
    hidden = int(spec["hidden"])
    if values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"{backbone} array must have shape (N, {width})")
    offset = hidden * (3 * depth_idx + pool_idx)
    return values[:, offset : offset + hidden]


def slice_backbone_all_blocks(array: np.ndarray, backbone: str) -> dict[tuple[int, int], np.ndarray]:
    """Return the nine block views in depth-major, pool-minor order."""
    return {
        (depth_idx, pool_idx): slice_backbone_block(array, backbone, depth_idx, pool_idx)
        for depth_idx in range(3)
        for pool_idx in range(3)
    }


def reconstruct_from_nine_slices(
    slices: Mapping[tuple[int, int], np.ndarray] | Sequence[np.ndarray],
    backbone: str,
) -> np.ndarray:
    """Concatenate the canonical nine views in their original bitwise order."""
    spec = _backbone_spec(backbone)
    if isinstance(slices, Mapping):
        expected_keys = [(depth_idx, pool_idx) for depth_idx in range(3) for pool_idx in range(3)]
        if set(slices) != set(expected_keys):
            raise ValueError("Nine-slice mapping must contain each depth/pool pair exactly once")
        ordered = [slices[key] for key in expected_keys]
    else:
        ordered = list(slices)
        if len(ordered) != 9:
            raise ValueError("Nine-slice sequence must contain exactly nine blocks")
    hidden = int(spec["hidden"])
    if not ordered or any(np.asarray(block).ndim != 2 for block in ordered):
        raise ValueError("Each backbone slice must be a two-dimensional array")
    n_rows = np.asarray(ordered[0]).shape[0]
    dtype = np.asarray(ordered[0]).dtype
    for block in ordered:
        values = np.asarray(block)
        if values.shape != (n_rows, hidden) or values.dtype != dtype:
            raise ValueError("Nine-slice blocks have inconsistent row count, width, or dtype")
    result = np.concatenate(ordered, axis=1)
    if result.shape[1] != int(spec["width"]):
        raise ValueError("Reconstructed backbone width mismatch")
    return result


def _query_output(
    args: Sequence[str], query_fn: Callable[[Sequence[str]], Any] | Mapping[str, Any] | None
) -> str:
    if query_fn is None:
        result = subprocess.run(
            ["nvidia-smi", *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout
    if isinstance(query_fn, Mapping):
        query = next((item for item in args if item.startswith("--query-")), "")
        keys = (query, " ".join(args), query.removeprefix("--query-"))
        for key in keys:
            if key in query_fn:
                value = query_fn[key]
                return value.decode() if isinstance(value, bytes) else str(value)
        raise ValueError(f"query_fn mapping has no result for {query}")
    try:
        result = query_fn(tuple(args))
    except TypeError:
        result = query_fn(" ".join(args))  # type: ignore[arg-type]
    if hasattr(result, "stdout"):
        result = result.stdout
    if isinstance(result, bytes):
        return result.decode("utf-8", errors="replace")
    return str(result)


def _csv_rows(output: str) -> list[list[str]]:
    return [[value.strip() for value in row] for row in csv.reader(io.StringIO(output)) if row]


def _memory_value(value: str) -> int:
    cleaned = value.strip().replace("MiB", "").replace("mib", "").strip()
    if cleaned.casefold() in {"n/a", "[n/a]", "not supported", ""}:
        return 0
    try:
        return int(float(cleaned))
    except ValueError as exc:
        raise ValueError(f"Invalid nvidia-smi memory value: {value!r}") from exc


def check_gpu_safety(
    gpu_id: int = 4,
    *,
    max_used_mib: int = 2000,
    stub_exempt_mib: int = 500,
    query_fn: Callable[[Sequence[str]], Any] | Mapping[str, Any] | None = None,
    own_pids: Iterable[int] | None = None,
    child_pids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Read GPU and compute-app occupancy; never signals or changes any process."""
    stats_args = (
        "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    uuid_args = ("--query-gpu=index,uuid", "--format=csv,noheader,nounits")
    apps_args = (
        "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    )
    result: dict[str, Any] = {
        "gpu_id": int(gpu_id),
        "safe": False,
        "status": "OCCUPIED_UNSAFE",
        "memory_used_mib": None,
        "utilization_gpu": None,
        "gpu_uuid": None,
        "active_processes": [],
        "competing_processes": [],
        "reason": "GPU state has not been verified",
    }
    try:
        gpu_rows = _csv_rows(_query_output(stats_args, query_fn))
        uuid_rows = _csv_rows(_query_output(uuid_args, query_fn))
        app_rows = _csv_rows(_query_output(apps_args, query_fn))
        gpu_stats: dict[int, tuple[int, int]] = {}
        for row in gpu_rows:
            if len(row) >= 3:
                gpu_stats[int(row[0])] = (_memory_value(row[1]), _memory_value(row[2]))
        uuid_by_gpu = {int(row[0]): row[1] for row in uuid_rows if len(row) >= 2}
        if gpu_id not in gpu_stats:
            result["reason"] = f"GPU {gpu_id} is absent from nvidia-smi output"
            return result
        memory_used, utilization = gpu_stats[gpu_id]
        gpu_uuid = uuid_by_gpu.get(gpu_id)
        if not gpu_uuid:
            result["reason"] = f"GPU {gpu_id} has no index-to-UUID mapping"
            return result
        ignored = {os.getpid(), *(int(pid) for pid in (own_pids or ())), *(int(pid) for pid in (child_pids or ()))}
        processes: list[dict[str, Any]] = []
        competitors: list[dict[str, Any]] = []
        for row in app_rows:
            if len(row) < 4 or (gpu_uuid is not None and row[0] != gpu_uuid):
                continue
            try:
                pid = int(row[1])
            except ValueError:
                pid = -1
            used_mib = _memory_value(row[3])
            proc = {"gpu_uuid": row[0], "pid": pid, "process_name": row[2], "used_memory_mib": used_mib}
            processes.append(proc)
            if pid not in ignored and used_mib >= int(stub_exempt_mib):
                competitors.append(proc)
        safe = memory_used < int(max_used_mib) and not competitors
        result.update(
            {
                "safe": safe,
                "status": "SAFE" if safe else "OCCUPIED_UNSAFE",
                "memory_used_mib": memory_used,
                "utilization_gpu": utilization,
                "gpu_uuid": gpu_uuid,
                "active_processes": processes,
                "competing_processes": competitors,
                "reason": (
                    "GPU is below memory limit and has no competing compute process"
                    if safe
                    else "GPU memory limit reached or a competing compute process is present"
                ),
            }
        )
        return result
    except Exception as exc:
        result["reason"] = f"Could not verify GPU safety: {exc}"
        result["error"] = type(exc).__name__
        return result


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _set_cpu_thread_limits(threads: int) -> dict[str, Any]:
    global _ACTIVE_THREADPOOL_LIMITER
    applied_threads = max(1, min(16, int(threads)))
    value = str(applied_threads)
    environment = {}
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = value
        environment[name] = value
    state: dict[str, Any] = {
        "requested_threads": applied_threads,
        "environment": environment,
        "torch_set_num_threads": False,
        "threadpoolctl_available": False,
        "threadpool_limits_applied": False,
        "threadpoolctl_pools": [],
    }
    try:
        import torch

        torch.set_num_threads(applied_threads)
        state["torch_set_num_threads"] = True
    except Exception:
        pass
    try:
        import threadpoolctl

        _ACTIVE_THREADPOOL_LIMITER = threadpoolctl.threadpool_limits(limits=applied_threads)
        state["threadpoolctl_available"] = True
        state["threadpool_limits_applied"] = True
        info_fn = getattr(threadpoolctl, "threadpool_info", None)
        if callable(info_fn):
            state["threadpoolctl_pools"] = [
                {
                    key: pool.get(key)
                    for key in ("user_api", "internal_api", "prefix", "num_threads")
                    if key in pool
                }
                for pool in info_fn()
            ]
    except ImportError:
        state["threadpoolctl_error"] = "threadpoolctl is unavailable"
    except Exception as exc:
        state["threadpoolctl_error"] = f"{type(exc).__name__}: {exc}"
    return state


def select_authorized_device(
    preferred_gpu: int = 4,
    *,
    fallback_cpu_threads: int = 16,
    allow_cuda: bool = True,
    query_fn: Callable[[Sequence[str]], Any] | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select a verified visible CUDA device or cap all CPU thread pools at 16."""
    if fallback_cpu_threads < 1:
        raise ValueError("fallback_cpu_threads must be at least one")
    if not allow_cuda:
        safety = {"safe": False, "reason": "CUDA is disabled by caller"}
    elif int(preferred_gpu) != 4:
        safety = {
            "safe": False,
            "gpu_id": int(preferred_gpu),
            "reason": "R08 is authorized to use physical GPU 4 only",
        }
    else:
        safety = check_gpu_safety(preferred_gpu, query_fn=query_fn)
    if allow_cuda and safety.get("safe"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(preferred_gpu))
        if _cuda_available():
            threadpool_state = _set_cpu_thread_limits(4)
            return {
                "device": "cuda:0",
                "physical_gpu": int(preferred_gpu),
                "cuda_visible_devices": str(int(preferred_gpu)),
                "cpu_threads": 4,
                "threadpool_limit_state": threadpool_state,
                "gpu_safety": safety,
            }
    threads = min(16, int(fallback_cpu_threads))
    threadpool_state = _set_cpu_thread_limits(threads)
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    return {
        "device": "cpu",
        "physical_gpu": None,
        "cuda_visible_devices": None,
        "cpu_threads": threads,
        "threadpool_limit_state": threadpool_state,
        "gpu_safety": safety,
    }


class ComputeContentionError(RuntimeError):
    """Recoverable stop signal when an authorized GPU becomes unsafe."""

    def __init__(self, status: Mapping[str, Any]):
        self.status = dict(status)
        super().__init__(f"GPU {self.status.get('gpu_id')} became unsafe: {self.status.get('reason')}")


class ContentionMonitor:
    """Check GPU contention at fit boundaries and at least once per 60 seconds."""

    def __init__(
        self,
        gpu_id: int = 4,
        *,
        max_used_mib: int = 2000,
        stub_exempt_mib: int = 500,
        query_fn: Callable[[Sequence[str]], Any] | Mapping[str, Any] | None = None,
        interval_seconds: float = 60.0,
        own_pids: Iterable[int] | None = None,
        child_pids: Iterable[int] | None = None,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.gpu_id = int(gpu_id)
        self.max_used_mib = int(max_used_mib)
        self.stub_exempt_mib = int(stub_exempt_mib)
        self.query_fn = query_fn
        self.interval_seconds = max(60.0, float(interval_seconds))
        self.own_pids = tuple(own_pids or ())
        self.child_pids = tuple(child_pids or ())
        self.clock_fn = clock_fn
        self.last_check_time: float | None = None
        self.last_status: dict[str, Any] | None = None

    def check(self) -> dict[str, Any]:
        status = check_gpu_safety(
            self.gpu_id,
            max_used_mib=self.max_used_mib,
            stub_exempt_mib=self.stub_exempt_mib,
            query_fn=self.query_fn,
            own_pids=self.own_pids,
            child_pids=self.child_pids,
        )
        self.last_check_time = self.clock_fn()
        self.last_status = status
        if not status.get("safe"):
            raise ComputeContentionError(status)
        return status

    def fit_boundary(self) -> dict[str, Any]:
        """Force a safety check immediately before or after a fit."""
        return self.check()

    def check_if_due(self, *, force: bool = False) -> dict[str, Any] | None:
        now = self.clock_fn()
        if force or self.last_check_time is None or now - self.last_check_time >= self.interval_seconds:
            return self.check()
        return None


def _target_for_write(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None,
) -> tuple[pathlib.Path, pathlib.Path]:
    target, allowed_root = _validate_artifact_path(
        path,
        role,
        project_root=project_root,
        extra_allowed_roots=extra_allowed_roots,
        require_exists=False,
        allow_missing_parents=True,
    )
    try:
        os.lstat(target)
    except FileNotFoundError:
        pass
    else:
        raise ValueError(f"Refusing to overwrite an existing artifact: {target}")
    return target, allowed_root


def _open_or_create_parent_directory(target: pathlib.Path, allowed_root: pathlib.Path) -> int:
    """Create missing leaf directories only below a validated output root."""
    relative = target.relative_to(allowed_root)
    if not relative.parts:
        raise ValueError(f"Output path must name a file: {target}")
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    parent_fd = os.open(allowed_root, directory_flags)
    try:
        for part in relative.parts[:-1]:
            try:
                child_fd = os.open(part, directory_flags, dir_fd=parent_fd)
            except FileNotFoundError:
                try:
                    os.mkdir(part, mode=0o700, dir_fd=parent_fd)
                except FileExistsError:
                    pass
                child_fd = os.open(part, directory_flags, dir_fd=parent_fd)
            os.close(parent_fd)
            parent_fd = child_fd
        return parent_fd
    except BaseException:
        os.close(parent_fd)
        raise


def _atomic_write_bytes(
    data: bytes,
    target: pathlib.Path,
    allowed_root: pathlib.Path,
) -> str:
    digest = hashlib.sha256(data).hexdigest()
    relative = target.relative_to(allowed_root)
    parent_fd = _open_or_create_parent_directory(target, allowed_root)
    temp_name = f".r08-tmp-{os.getpid()}-{time.time_ns()}.part"
    temp_fd: int | None = None
    try:
        temp_fd = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=parent_fd,
        )
        with os.fdopen(temp_fd, "wb") as stream:
            temp_fd = None
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.stat(relative.parts[-1], dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ValueError(f"Refusing to overwrite an existing artifact: {target}")
        os.rename(temp_name, relative.parts[-1], src_dir_fd=parent_fd, dst_dir_fd=parent_fd)
        os.fsync(parent_fd)
    finally:
        if temp_fd is not None:
            os.close(temp_fd)
        os.close(parent_fd)
    return digest


def write_atomic_json(
    path: str | os.PathLike[str],
    value: Any,
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> str:
    target, allowed_root = _target_for_write(
        path, role, project_root=project_root, extra_allowed_roots=extra_allowed_roots
    )
    try:
        data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"JSON output is not serializable: {exc}") from exc
    return _atomic_write_bytes(data, target, allowed_root)


def write_atomic_npz(
    path: str | os.PathLike[str],
    arrays: Mapping[str, Any],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    compressed: bool = True,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> str:
    target, allowed_root = _target_for_write(
        path, role, project_root=project_root, extra_allowed_roots=extra_allowed_roots
    )
    if not isinstance(arrays, Mapping) or not arrays:
        raise ValueError("NPZ output requires a non-empty mapping of named arrays")
    safe_arrays: dict[str, np.ndarray] = {}
    for name, value in arrays.items():
        array = np.asarray(value)
        if array.dtype.hasobject:
            raise ValueError(f"NPZ array {name!r} has an object dtype")
        safe_arrays[str(name)] = array
    buffer = io.BytesIO()
    writer = np.savez_compressed if compressed else np.savez
    writer(buffer, **safe_arrays)
    return _atomic_write_bytes(buffer.getvalue(), target, allowed_root)


def write_atomic_parquet(
    path: str | os.PathLike[str],
    frame: pd.DataFrame,
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> str:
    target, allowed_root = _target_for_write(
        path, role, project_root=project_root, extra_allowed_roots=extra_allowed_roots
    )
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Parquet output must be a pandas DataFrame")
    buffer = io.BytesIO()
    try:
        frame.to_parquet(buffer, index=False)
    except Exception as exc:
        raise ValueError(f"Could not serialize Parquet output: {exc}") from exc
    return _atomic_write_bytes(buffer.getvalue(), target, allowed_root)


__all__ = [
    "ALLOWED_ARTIFACT_ROLES",
    "BACKBONE_ORDER",
    "BACKBONE_SPECS",
    "ContentionMonitor",
    "ComputeContentionError",
    "DESIGN_MEMO_SHA256",
    "DEPTH_LABELS",
    "F3_DIAGNOSTICS_SHA256",
    "FAMILY_MAP",
    "LABELS",
    "LABEL_TO_IDX",
    "NUM_CLASSES",
    "POOL_LABELS",
    "R06_SPLIT_SHA256",
    "R06_DEV_PROJECTION_SHA256",
    "R06_ADMISSION_MANIFEST_SHA256",
    "SCOPE_TAG",
    "SUBMISSION_CLEARANCE",
    "check_gpu_safety",
    "hash_and_read_bytes",
    "load_f3_cache_audit",
    "load_frozen_registry",
    "load_validated_json",
    "load_validated_npy",
    "load_validated_npz",
    "load_validated_parquet",
    "open_validated_regular_binary",
    "reconstruct_from_nine_slices",
    "select_authorized_device",
    "sha256_file",
    "slice_backbone_all_blocks",
    "slice_backbone_block",
    "validate_artifact_path",
    "validate_manifest_entries",
    "verify_and_load_frozen_cache",
    "verify_split_and_admission",
    "write_atomic_json",
    "write_atomic_npz",
    "write_atomic_parquet",
]
