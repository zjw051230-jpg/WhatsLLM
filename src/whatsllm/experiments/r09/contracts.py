"""R09 frozen contracts, guarded artifact access, and compute safety.

The module deliberately does not start work at import time. All artifact reads
validate role, suffix, path ancestry, and file type before opening or hashing.
R09 output publication is append-only/immutable; failed partial files stay in
their isolated attempt directory for later inspection.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import pathlib
import re
import stat
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, BinaryIO

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.common import compute_d2_class_weights as _compute_d2_weights
from whatsllm.experiments.r08 import contracts as _r08


SCOPE_TAG = "LOCAL_RESEARCH_ONLY"
SUBMISSION_CLEARANCE = "NOT_SUBMISSION_CLEARED"
R06_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
R09_DESIGN_MEMO_SHA256 = "af10fd476488adf2b9f0b6fbf91be017776067946018565c81664eca06c6547b"
R08_BUNDLE_SHA256 = "17d2338960a5a1e1d00e548d99b5200d97257f83484e4d404eed7639c8cfe26b"
ROW10_B8_LL_PIN = 1.6304149365639862

LABELS = _r08.LABELS
LABEL_TO_IDX = _r08.LABEL_TO_IDX
FAMILY_MAP = _r08.FAMILY_MAP
NUM_CLASSES = _r08.NUM_CLASSES
BACKBONE_ORDER = _r08.BACKBONE_ORDER
BACKBONE_SPECS = _r08.BACKBONE_SPECS
DEPTH_LABELS = _r08.DEPTH_LABELS
POOL_LABELS = _r08.POOL_LABELS


@dataclass(frozen=True)
class ArtifactRole:
    """A format and root allowlist for one artifact lane."""

    suffixes: tuple[str, ...]
    roots: tuple[str, ...]
    directory: bool = False


R09_ARTIFACT_ROLES: Mapping[str, ArtifactRole] = MappingProxyType(
    {
        "r09_registry_json": ArtifactRole((".json",), ("research/NTL-R09",)),
        "r09_manifest_json": ArtifactRole((".json",), ("runs/NTL-R09", "research/NTL-R09")),
        "r09_report_json": ArtifactRole((".json",), ("research/NTL-R09", "runs/NTL-R09")),
        "r09_oof_parquet": ArtifactRole((".parquet",), ("runs/NTL-R09",)),
        "r09_fit_npz": ArtifactRole((".npz",), ("runs/NTL-R09",)),
        "r09_track_a_cache_npz": ArtifactRole((".npz",), ("runs/NTL-R09",)),
        "r09_track_b_scores_parquet": ArtifactRole((".parquet",), ("runs/NTL-R09",)),
        "frozen_cache_npy": ArtifactRole((".npy",), ("runs/NTL-R07/frozen_embeddings_v2",)),
        "row_index_parquet": ArtifactRole((".parquet",), ("runs/NTL-R07/frozen_embeddings_v2",)),
        "split_csv": ArtifactRole((".csv",), ("research/NTL-R06/artifacts",)),
        "admission_json": ArtifactRole((".json",), ("data/curated/NTL-R06", "data/curated/NTL-R05B-DATA01")),
        "curated_parquet": ArtifactRole((".parquet",), ("data/curated/NTL-R06", "data/curated/NTL-R05B-DATA01")),
        "archived_oof_parquet": ArtifactRole((".parquet",), ("runs/NTL-R07",)),
        "r08_oof_parquet": ArtifactRole((".parquet",), ("runs/NTL-R08",)),
        "r08_diagnostics_json": ArtifactRole((".json",), ("research/NTL-R08",)),
        "r08_registry_json": ArtifactRole((".json",), ("research/NTL-R08",)),
        "r08_report_json": ArtifactRole((".json",), ("research/NTL-R08",)),
        "r08_manifest_json": ArtifactRole((".json",), ("runs/NTL-R08",)),
        "r09_design_memo_md": ArtifactRole((".md",), ("research/NTL-R09",)),
        "local_model_dir": ArtifactRole((), ("models",), directory=True),
    }
)

_FORBIDDEN_FRAGMENTS = ("holdout", "lockbox", "anyrouter", "quarantine")
_FORBIDDEN_COMPONENTS = {".config"}
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_ALLOWED_PHYSICAL_GPUS = frozenset((0, 1, 2, 4, 5))
_PERMANENTLY_EXCLUDED_GPUS = frozenset((3, 6, 7))
_ACTIVE_THREADPOOL_LIMITER: Any = None


def _project_root(project_root: str | os.PathLike[str]) -> pathlib.Path:
    try:
        root = pathlib.Path(project_root).expanduser().resolve(strict=True)
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Project root does not exist: {project_root}") from exc
    if not root.is_dir():
        raise ValueError(f"Project root is not a directory: {root}")
    return root


def _raw_path(value: str | os.PathLike[str]) -> str:
    try:
        return os.fspath(value).replace("\\", "/")
    except TypeError as exc:
        raise ValueError(f"Invalid artifact path: {value!r}") from exc


def _contains_traversal(value: str | os.PathLike[str]) -> bool:
    return ".." in _raw_path(value).split("/")


def _is_forbidden(path: pathlib.Path, raw: str) -> bool:
    raw_lower = raw.casefold().replace("\\", "/")
    components = [part.casefold() for part in pathlib.PurePosixPath(raw_lower).parts]
    path_components = [part.casefold() for part in path.parts]
    if any(part in _FORBIDDEN_COMPONENTS for part in components + path_components):
        return True
    if any(fragment in part for fragment in _FORBIDDEN_FRAGMENTS for part in components + path_components):
        return True
    if pathlib.PurePosixPath(raw_lower).name == "train.csv" or path.name.casefold() == "train.csv":
        return True
    return ".config" in components or ".config" in path_components


def _within(path: pathlib.Path, parent: pathlib.Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def _absolute_lexical(path: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(os.path.abspath(os.fspath(path)))


def _component_walk(
    candidate: pathlib.Path,
    anchor: pathlib.Path,
    *,
    require_exists: bool,
    final_directory: bool = False,
    allow_missing_parents: bool = False,
) -> None:
    """Inspect every component with lstat; never follow a symlink."""
    try:
        relative = candidate.relative_to(anchor)
    except ValueError as exc:
        raise ValueError(f"Path is outside its allowlisted directory: {candidate}") from exc
    if not relative.parts:
        raise ValueError(f"Artifact path must identify a child: {candidate}")
    current = anchor
    for index, part in enumerate(relative.parts):
        current = current / part
        is_final = index == len(relative.parts) - 1
        try:
            info = os.lstat(current)
        except FileNotFoundError:
            if not require_exists and (is_final or allow_missing_parents):
                return
            raise ValueError(f"Artifact path does not exist: {current}")
        except OSError as exc:
            raise ValueError(f"Cannot inspect artifact path component {current}: {exc}") from exc
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f"Symlinks are forbidden in artifact paths: {current}")
        if is_final:
            if final_directory:
                if not stat.S_ISDIR(info.st_mode):
                    raise ValueError(f"Artifact is not a directory: {current}")
            elif not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Artifact is not a regular file: {current}")
        elif not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"Artifact parent is not a directory: {current}")


def _validate_local_model_dir_path(
    path: str | os.PathLike[str],
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Allow model directories in the project or its authorized sibling models/ lane."""
    raw = _raw_path(path)
    raw_path_obj = pathlib.Path(os.path.expanduser(raw))
    raw_parts = pathlib.PurePosixPath(raw).parts
    if raw_path_obj.is_absolute():
        if ".." in raw_parts:
            raise ValueError(f"Path traversal is forbidden: {raw}")
    elif ".." in raw_parts:
        if not (
            len(raw_parts) >= 3
            and raw_parts[0] == ".."
            and raw_parts[1] == "models"
            and ".." not in raw_parts[2:]
        ):
            raise ValueError(f"Path traversal is outside the authorized sibling models directory: {raw}")
    if _is_forbidden(pathlib.Path(raw), raw):
        raise ValueError(f"Protected artifact path is forbidden: {raw}")
    if extra_allowed_roots:
        raise ValueError("local_model_dir does not accept additional allowlisted roots")

    root = _project_root(project_root)
    lexical_root = _absolute_lexical(pathlib.Path(project_root).expanduser())
    lexical_parent = lexical_root.parent
    if raw_path_obj.is_absolute():
        lexical_candidate = _absolute_lexical(raw_path_obj)
        if _within(lexical_candidate, lexical_root):
            candidate = root / lexical_candidate.relative_to(lexical_root)
        elif _within(lexical_candidate, lexical_parent):
            candidate = root.parent / lexical_candidate.relative_to(lexical_parent)
        else:
            candidate = lexical_candidate
    elif raw_parts and raw_parts[0] == "..":
        candidate = _absolute_lexical(root.parent.joinpath(*raw_parts[1:]))
    else:
        candidate = _absolute_lexical(root / raw_path_obj)
    if _is_forbidden(candidate, raw):
        raise ValueError(f"Protected artifact path is forbidden: {raw}")

    allowed_roots = (root / "models", root.parent / "models")
    matches = [base for base in allowed_roots if _within(candidate, base) and candidate != base]
    if not matches:
        raise ValueError(f"local_model_dir must be strictly inside project models/ or its sibling models/: {candidate}")
    allowed_root = max(matches, key=lambda item: len(item.parts))
    anchor = root if allowed_root == root / "models" else root.parent
    _component_walk(allowed_root, anchor, require_exists=True, final_directory=True)
    _component_walk(candidate, allowed_root, require_exists=True, final_directory=True)
    try:
        resolved = candidate.resolve(strict=True)
        resolved_root = allowed_root.resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Could not resolve model directory: {candidate}") from exc
    if resolved == resolved_root or not _within(resolved, resolved_root) or not resolved.is_dir():
        raise ValueError(f"Model directory is not strictly inside its allowlisted models root: {resolved}")
    return resolved, allowed_root


def _validate_artifact_path(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
    require_exists: bool = True,
    allow_missing_parents: bool = False,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Validate role and full path before any content open/hash operation."""
    if role not in R09_ARTIFACT_ROLES:
        raise ValueError(f"Unregistered artifact role: {role!r}")
    if role == "local_model_dir":
        return _validate_local_model_dir_path(
            path,
            project_root=project_root,
            extra_allowed_roots=extra_allowed_roots,
        )
    raw = _raw_path(path)
    if _contains_traversal(path):
        raise ValueError(f"Path traversal is forbidden: {raw}")
    role_spec = R09_ARTIFACT_ROLES[role]
    root = _project_root(project_root)
    raw_path_obj = pathlib.Path(os.path.expanduser(raw))
    if raw_path_obj.is_absolute():
        lexical_candidate = _absolute_lexical(raw_path_obj)
        lexical_root = _absolute_lexical(pathlib.Path(project_root).expanduser())
        candidate = (
            root / lexical_candidate.relative_to(lexical_root)
            if _within(lexical_candidate, lexical_root)
            else lexical_candidate
        )
    else:
        candidate = _absolute_lexical(root / raw_path_obj)
    if _is_forbidden(candidate, raw):
        raise ValueError(f"Protected artifact path is forbidden: {raw}")
    if not role_spec.directory and candidate.suffix.casefold() not in role_spec.suffixes:
        raise ValueError(f"Role {role!r} does not allow suffix {candidate.suffix!r}")

    roots = [_absolute_lexical(root / relative) for relative in role_spec.roots]
    for extra in extra_allowed_roots or ():
        extra_path = pathlib.Path(os.path.expanduser(os.fspath(extra)))
        roots.append(_absolute_lexical(extra_path if extra_path.is_absolute() else root / extra_path))
    matches = [allowed for allowed in roots if _within(candidate, allowed)]
    if not matches:
        raise ValueError(f"Artifact path is outside allowlisted roots for {role!r}: {candidate}")
    allowed_root = max(matches, key=lambda item: len(item.parts))
    if _is_forbidden(allowed_root, os.fspath(allowed_root)):
        raise ValueError(f"Protected allowlisted root is forbidden: {allowed_root}")

    if _within(allowed_root, root):
        _component_walk(
            allowed_root,
            root,
            require_exists=require_exists,
            final_directory=True,
            allow_missing_parents=allow_missing_parents,
        )
        anchor = allowed_root
    else:
        anchor = pathlib.Path(allowed_root.anchor)
        _component_walk(
            allowed_root,
            anchor,
            require_exists=True,
            final_directory=True,
        )
    _component_walk(
        candidate,
        allowed_root,
        require_exists=require_exists,
        final_directory=role_spec.directory,
        allow_missing_parents=allow_missing_parents,
    )
    if require_exists:
        try:
            resolved = candidate.resolve(strict=True)
            resolved_root = allowed_root.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Could not resolve artifact path: {candidate}") from exc
        if not _within(resolved, resolved_root):
            raise ValueError(f"Resolved artifact path is outside allowlisted roots: {resolved}")
        return resolved, allowed_root
    return candidate, allowed_root


def validate_artifact_path(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str] = ".",
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> pathlib.Path:
    """Validate role, suffix, boundary, ancestry, symlinks, and file type."""
    candidate, _ = _validate_artifact_path(
        path,
        role,
        project_root=project_root,
        extra_allowed_roots=extra_allowed_roots,
        require_exists=True,
    )
    return candidate


def _open_fd_after_validation(candidate: pathlib.Path, allowed_root: pathlib.Path) -> int:
    relative = candidate.relative_to(allowed_root)
    if not relative.parts:
        raise ValueError(f"An artifact path must name a file: {candidate}")
    directory_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    file_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    parent_fd: int | None = None
    try:
        parent_fd = os.open(allowed_root, directory_flags)
        for component in relative.parts[:-1]:
            next_fd = os.open(component, directory_flags, dir_fd=parent_fd)
            os.close(parent_fd)
            parent_fd = next_fd
        file_fd = os.open(relative.parts[-1], file_flags, dir_fd=parent_fd)
        if not stat.S_ISREG(os.fstat(file_fd).st_mode):
            os.close(file_fd)
            raise ValueError(f"Artifact is not a regular file: {candidate}")
        return file_fd
    finally:
        if parent_fd is not None:
            os.close(parent_fd)


def open_validated_regular_binary(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str] = ".",
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> BinaryIO:
    """Open only a prevalidated regular file using no-follow directory FDs."""
    candidate, allowed_root = _validate_artifact_path(
        path,
        role,
        project_root=project_root,
        extra_allowed_roots=extra_allowed_roots,
        require_exists=True,
    )
    descriptor = _open_fd_after_validation(candidate, allowed_root)
    try:
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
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
    project_root: str | os.PathLike[str] = ".",
    expected_sha256: str | None = None,
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> tuple[bytes, str]:
    """Read and hash bytes through one validated descriptor."""
    with open_validated_regular_binary(
        path,
        role,
        project_root=project_root,
        extra_allowed_roots=extra_allowed_roots,
    ) as stream:
        data, digest = _read_and_hash_stream(stream)
    if expected_sha256 is not None and digest.casefold() != str(expected_sha256).casefold():
        raise ValueError(f"SHA-256 mismatch for {path}: {digest} != {expected_sha256}")
    return data, digest


def _validated_json_from_bytes(data: bytes, path: str | os.PathLike[str]) -> Any:
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON artifact {path}: {exc}") from exc


def load_validated_json(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str] = ".",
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
    return _validated_json_from_bytes(data, path)


def _numeric_array(array: np.ndarray, *, source: str) -> np.ndarray:
    if array.dtype.hasobject or not (np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_)):
        raise ValueError(f"{source} must contain non-object numeric arrays")
    return array


def load_validated_npy(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str] = ".",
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
        value = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:
        raise ValueError(f"Invalid NPY artifact {path}: {exc}") from exc
    return _numeric_array(np.asarray(value), source=str(path))


def load_validated_npz(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str] = ".",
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
                    raise ValueError(f"NPZ entry {key!r} has an object dtype")
                result[str(key)] = value.copy()
    except Exception as exc:
        raise ValueError(f"Invalid NPZ artifact {path}: {exc}") from exc
    return result


def load_validated_parquet(
    path: str | os.PathLike[str],
    role: str,
    *,
    project_root: str | os.PathLike[str] = ".",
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
    project_root: str | os.PathLike[str] = ".",
    role_map: Mapping[str, str],
    extra_allowed_roots: Iterable[str | os.PathLike[str]] | None = None,
) -> list[pathlib.Path]:
    """Validate every declared path before callers open any referenced entry."""
    if not isinstance(manifest_dict, Mapping):
        raise ValueError("Manifest must be a mapping")
    entries: list[tuple[str, Any, str | None, str | None]] = []

    def visit(value: Any, key_path: tuple[str, ...] = (), logical_name: str | None = None) -> None:
        if isinstance(value, Mapping):
            explicit_role = value.get("role")
            local_name = value.get("name") or value.get("artifact") or value.get("id") or logical_name
            for key, child in value.items():
                key_text = str(key)
                folded = key_text.casefold()
                is_path = folded in {"path", "relative_path", "artifact_path"} or folded.endswith("_path")
                if is_path:
                    entries.append((".".join((*key_path, key_text)), child, str(explicit_role) if explicit_role else None, str(local_name) if local_name is not None else None))
                else:
                    visit(child, (*key_path, key_text), str(local_name or key_text))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, (*key_path, str(index)), logical_name)

    visit(manifest_dict)
    resolved: list[tuple[str, str, str | os.PathLike[str]]] = []
    for key_path, item_path, explicit_role, logical_name in entries:
        if not isinstance(item_path, (str, os.PathLike)) or not os.fspath(item_path):
            raise ValueError(f"Manifest path entry {key_path!r} must be a non-empty path")
        role = (
            explicit_role
            or role_map.get(key_path)
            or role_map.get(str(item_path))
            or role_map.get(key_path.rsplit(".", 1)[-1])
            or (role_map.get(logical_name) if logical_name is not None else None)
        )
        if role is None:
            logical = key_path.split(".")[-2] if "." in key_path else key_path
            role = role_map.get(logical) or role_map.get("default")
        if role not in R09_ARTIFACT_ROLES:
            raise ValueError(f"Manifest path entry {key_path!r} has no registered artifact role")
        resolved.append((key_path, role, item_path))

    # Resolve every role/path pair before returning any path to a reader.
    validated: list[pathlib.Path] = []
    for _, role, item_path in resolved:
        validated.append(
            validate_artifact_path(
                item_path,
                role,
                project_root=project_root,
                extra_allowed_roots=extra_allowed_roots,
            )
        )
    return validated


def _require_sha(value: Any, *, source: str) -> str:
    digest = str(value or "")
    if not _SHA256_RE.fullmatch(digest):
        raise ValueError(f"Invalid SHA-256 digest in {source}")
    return digest.casefold()


def load_r09_registry(
    path: str | os.PathLike[str] = "research/NTL-R09/EXPERIMENT_REGISTRY.json",
    *,
    project_root: str | os.PathLike[str] = ".",
) -> tuple[dict[str, Any], str]:
    """Load the frozen R09 registry and verify memo, split, and config IDs."""
    root = _project_root(project_root)
    data, registry_sha = hash_and_read_bytes(path, "r09_registry_json", project_root=root)
    registry = _validated_json_from_bytes(data, path)
    if not isinstance(registry, dict):
        raise ValueError("R09 registry must be a JSON object")
    if registry.get("schema_version") != "ntl_r09_registry_v1" or registry.get("experiment") != "NTL-R09":
        raise ValueError("R09 registry schema or experiment identifier mismatch")
    if registry.get("scope_tag") != SCOPE_TAG or registry.get("submission_clearance") != SUBMISSION_CLEARANCE:
        raise ValueError("R09 registry scope tags mismatch")
    if registry.get("design_memo_path") != "research/NTL-R09/R09_DESIGN_MEMO.md":
        raise ValueError("R09 registry design memo path mismatch")
    if str(registry.get("design_memo_sha256", "")).casefold() != R09_DESIGN_MEMO_SHA256:
        raise ValueError("R09 registry design memo SHA-256 pin mismatch")
    if str(registry.get("r08_bundle_sha256", "")).casefold() != R08_BUNDLE_SHA256:
        raise ValueError("R09 registry R08 bundle SHA-256 pin mismatch")
    split = registry.get("split_contract")
    if not isinstance(split, Mapping) or str(split.get("r06_split_sha256", "")).casefold() != R06_SPLIT_SHA256:
        raise ValueError("R09 registry R06 split SHA-256 pin mismatch")
    frozen_counts = {
        "dev_prompts": 50,
        "classes": NUM_CLASSES,
        "dev_rows": 900,
        "folds": 5,
        "p1_rows": 2466,
        "p1_prompts": 137,
        "p2_rows": 767,
        "p2_prompts": 69,
        "total_cached_rows": 4133,
    }
    if any(int(split.get(key, -1)) != value for key, value in frozen_counts.items()):
        raise ValueError("R09 registry split/admission counts disagree with frozen contracts")
    frozen_ids = {
        *(f"R09-A{index:02d}" for index in range(1, 7)),
        *(f"R09-B{index:02d}" for index in range(1, 4)),
        *(f"R09-C{index:02d}" for index in range(1, 6)),
        *(f"R09-D{index:02d}" for index in range(1, 5)),
    }
    configs = registry.get("frozen_base_configs")
    if not isinstance(configs, list):
        raise ValueError("R09 registry frozen_base_configs must be a list")
    ids = [str(item.get("config_id", "")) for item in configs if isinstance(item, Mapping)]
    if len(configs) != 18 or len(ids) != 18 or len(set(ids)) != 18 or set(ids) != frozen_ids:
        raise ValueError("R09 registry must contain exactly the 18 frozen configuration IDs")
    memo_data, memo_sha = hash_and_read_bytes(
        registry["design_memo_path"],
        "r09_design_memo_md",
        project_root=root,
        expected_sha256=R09_DESIGN_MEMO_SHA256,
    )
    if hashlib.sha256(memo_data).hexdigest() != memo_sha:
        raise ValueError("R09 design memo digest did not reproduce through its validated handle")
    return registry, registry_sha


def canonical_row_order(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a stable ID-sorted copy after rejecting ambiguous row identity."""
    if not isinstance(frame, pd.DataFrame) or "id" not in frame.columns:
        raise ValueError("Canonical row ordering requires a DataFrame with id")
    if frame.columns.duplicated().any():
        raise ValueError("Canonical row ordering rejects duplicate column names")
    ids = frame["id"].astype("string")
    if ids.isna().any() or ids.duplicated().any():
        raise ValueError("Canonical row ordering requires non-empty unique IDs")
    result = frame.copy()
    result["id"] = ids.astype(str)
    return result.sort_values("id", kind="stable").reset_index(drop=True)


def compute_d2_class_weights(
    models: Sequence[str],
    source_groups: Sequence[str],
    *,
    official_to_external_ratio: float = 2.0,
) -> np.ndarray:
    """Return the frozen R07 D2 row weights used by R09 supervised fits."""
    return _compute_d2_weights(
        models,
        source_groups,
        official_to_external_ratio=official_to_external_ratio,
    )


def _verify_d2_weight_masses(frames: Mapping[str, pd.DataFrame]) -> np.ndarray:
    joined = pd.concat([frames["dev"], frames["p1"], frames["p2"]], ignore_index=True)
    labels = joined["label"].astype(str).to_numpy()
    sources = joined["source_group"].astype(str).to_numpy()
    weights = compute_d2_class_weights(labels, sources)
    if weights.shape != (len(joined),) or not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("D2 class weights are malformed")
    expected_class_mass = float(len(joined)) / float(NUM_CLASSES)
    for label in LABELS:
        mask = labels == label
        class_mass = float(weights[mask].sum())
        if not np.isclose(class_mass, expected_class_mass, rtol=1e-12, atol=1e-9):
            raise ValueError(f"D2 class {label} does not have equal class mass ({class_mass} vs {expected_class_mass})")
        official = float(weights[mask & (sources == "official")].sum())
        external = float(weights[mask & (sources != "official")].sum())
        has_official = bool((mask & (sources == "official")).any())
        has_external = bool((mask & (sources != "official")).any())
        if has_official and has_external:
            if not np.isclose(official / class_mass, 2.0 / 3.0, rtol=1e-12, atol=1e-12) or not np.isclose(external / class_mass, 1.0 / 3.0, rtol=1e-12, atol=1e-12):
                raise ValueError(f"D2 class {label} violates its 2:1 Official:external mass contract")
        elif has_official and not np.isclose(official / class_mass, 1.0, rtol=1e-12, atol=1e-12):
            raise ValueError(f"D2 class {label} without external rows must have Official mass one")
        elif has_external and not np.isclose(external / class_mass, 1.0, rtol=1e-12, atol=1e-12):
            raise ValueError(f"D2 class {label} without Official rows must have external mass one")
    return weights


def verify_split_and_admission_r09(
    project_root: str | os.PathLike[str] = ".",
) -> dict[str, pd.DataFrame]:
    """Verify frozen Dev/P1/P2 provenance and attach canonical R09 row fields."""
    root = _project_root(project_root)
    raw = _r08.verify_split_and_admission(root)
    required = {"dev": 900, "p1": 2466, "p2": 767}
    result: dict[str, pd.DataFrame] = {}
    for key, count in required.items():
        frame = raw[key].copy()
        if len(frame) != count:
            raise ValueError(f"R09 {key.upper()} row count mismatch: {len(frame)} != {count}")
        if "label" not in frame and "model" in frame:
            frame["label"] = frame["model"].astype(str)
        if "model" not in frame:
            frame["model"] = frame["label"].astype(str)
        if key == "dev":
            if "fold" not in frame:
                frame["fold"] = pd.to_numeric(frame["r06_dev_fold"], errors="raise").astype(int)
            frame["row_pool"] = "official_dev"
            frame["source_group"] = "official"
            frame["prompt_key"] = "dev::" + frame["prompt_id"].astype(str)
        else:
            frame["fold"] = -1
            frame["row_pool"] = key.upper()
            frame["source_group"] = key
            frame["prompt_key"] = key + "::" + frame["prompt_id"].astype(str)
        if frame["prompt_id"].isna().any() or frame["id"].isna().any():
            raise ValueError(f"R09 {key.upper()} identity fields contain null values")
        if not set(frame["label"].astype(str)).issubset(set(LABELS)):
            raise ValueError(f"R09 {key.upper()} contains labels outside the canonical roster")
        result[key] = canonical_row_order(frame)
    joined_ids = pd.concat([result[key]["id"] for key in ("dev", "p1", "p2")], ignore_index=True)
    if joined_ids.duplicated().any():
        raise ValueError("R09 Dev/P1/P2 contain duplicate canonical IDs")
    if result["dev"]["prompt_id"].nunique() != 50 or not result["dev"]["fold"].value_counts().sort_index().eq(180).all():
        raise ValueError("R09 Dev prompt/fold roster mismatch")
    if result["p1"]["prompt_id"].nunique() != 137 or result["p2"]["prompt_id"].nunique() != 69:
        raise ValueError("R09 admitted external prompt roster mismatch")
    _verify_d2_weight_masses(result)
    return result


def _reference_data(reference_data: Mapping[str, pd.DataFrame] | None, project_root: pathlib.Path) -> Mapping[str, pd.DataFrame]:
    if reference_data is None:
        return verify_split_and_admission_r09(project_root)
    if not {"dev", "p1", "p2"}.issubset(reference_data):
        raise ValueError("Reference data must contain dev, p1, and p2")
    return reference_data


def verify_and_load_r07_cache(
    cache_dir: str | os.PathLike[str] = "runs/NTL-R07/frozen_embeddings_v2",
    *,
    project_root: str | os.PathLike[str] = ".",
    expected_audit: Mapping[str, Any] | None = None,
    backbones: Sequence[str] = BACKBONE_ORDER,
    expected_row_count: int = 4133,
    reference_data: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Verify the R07 four-column producer index and lossless FP32 cache."""
    root = _project_root(project_root)
    requested = tuple(backbones)
    if not requested or len(set(requested)) != len(requested) or any(name not in BACKBONE_SPECS for name in requested):
        raise ValueError("Requested backbone list is empty, duplicated, or unknown")
    raw_cache = pathlib.Path(os.path.expanduser(os.fspath(cache_dir)))
    cache_path = _absolute_lexical(raw_cache if raw_cache.is_absolute() else root / raw_cache)
    row_path = cache_path / "row_index.parquet"
    array_paths = {name: cache_path / f"{name}.npy" for name in requested}

    # Validate the complete read set before the first open, hash, or parse.
    validated_row = validate_artifact_path(row_path, "row_index_parquet", project_root=root)
    validated_arrays = {
        name: validate_artifact_path(path, "frozen_cache_npy", project_root=root)
        for name, path in array_paths.items()
    }
    if expected_audit is None:
        expected_audit = _r08.load_f3_cache_audit(project_root=root)
    expected_digests: dict[str, str] = {}
    row_digest = expected_audit.get("row_index.parquet") or expected_audit.get("row_index_sha256")
    if row_digest is None:
        raise ValueError("R07 cache audit is missing the row-index digest")
    expected_digests["row_index.parquet"] = _require_sha(row_digest, source="R07 row index")
    audit_backbones = expected_audit.get("backbones", {})
    for name in requested:
        digest = expected_audit.get(f"{name}.npy")
        if digest is None and isinstance(audit_backbones, Mapping) and isinstance(audit_backbones.get(name), Mapping):
            digest = audit_backbones[name].get("sha256")
        if digest is None:
            raise ValueError(f"R07 cache audit is missing the {name} digest")
        expected_digests[f"{name}.npy"] = _require_sha(digest, source=name)

    row_index = load_validated_parquet(
        validated_row,
        "row_index_parquet",
        project_root=root,
        expected_sha256=expected_digests["row_index.parquet"],
    )
    expected_columns = ["id", "prompt_key", "model", "source_group"]
    if row_index.columns.duplicated().any() or set(row_index.columns) != set(expected_columns) or len(row_index.columns) != 4:
        raise ValueError("R07 producer row index must have exactly id, prompt_key, model, source_group")
    refs = _reference_data(reference_data, root)
    expected_identity = _r08._reference_identity_frame(refs)
    row_index = _r08._cache_identity_frame(row_index[expected_columns], expected_identity)
    if len(row_index) != int(expected_row_count):
        raise ValueError(f"R07 cache row count mismatch: {len(row_index)} != {expected_row_count}")
    if expected_row_count == 4133 and row_index["row_pool"].value_counts().to_dict() != {"P1": 2466, "official_dev": 900, "P2": 767}:
        raise ValueError("R07 cache row-pool counts mismatch")

    arrays: dict[str, np.ndarray] = {}
    digests = {"row_index.parquet": expected_digests["row_index.parquet"]}
    for name in requested:
        values, digest = hash_and_read_bytes(
            validated_arrays[name],
            "frozen_cache_npy",
            project_root=root,
            expected_sha256=expected_digests[f"{name}.npy"],
        )
        try:
            array = np.load(io.BytesIO(values), allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"Invalid R07 frozen cache array {name}: {exc}") from exc
        spec = BACKBONE_SPECS[name]
        expected_shape = (int(expected_row_count), int(spec["width"]))
        if array.shape != expected_shape or array.dtype != np.dtype(np.float32):
            raise ValueError(f"{name} cache shape/dtype mismatch: {array.shape}/{array.dtype}, expected {expected_shape}/float32")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} cache contains NaN or Inf")
        slices = _r08.slice_backbone_all_blocks(array, name)
        reconstructed = _r08.reconstruct_from_nine_slices(slices, name)
        if reconstructed.dtype != array.dtype or reconstructed.shape != array.shape or not np.array_equal(reconstructed.view(np.uint32), array.view(np.uint32)):
            raise ValueError(f"{name} cache nine-slice reconstruction is not bitwise exact")
        arrays[name] = array
        digests[f"{name}.npy"] = digest
    return {"row_index": row_index, "arrays": arrays, "sha256": digests}


def _directory_fd_under_root(
    target_dir: pathlib.Path,
    *,
    project_root: pathlib.Path,
    create: bool,
) -> int:
    try:
        relative = target_dir.relative_to(project_root)
    except ValueError as exc:
        raise ValueError(f"Output directory is outside the project root: {target_dir}") from exc
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(project_root, flags)
    try:
        for component in relative.parts:
            try:
                child = os.open(component, flags, dir_fd=descriptor)
            except FileNotFoundError:
                if not create:
                    raise ValueError(f"Output directory does not exist: {target_dir}")
                try:
                    os.mkdir(component, mode=0o700, dir_fd=descriptor)
                except FileExistsError:
                    pass
                child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _allowed_r09_directory(
    path: str | os.PathLike[str], *, project_root: str | os.PathLike[str], create: bool
) -> tuple[pathlib.Path, pathlib.Path]:
    root = _project_root(project_root)
    raw = _raw_path(path)
    if _contains_traversal(path) or _is_forbidden(pathlib.Path(raw), raw):
        raise ValueError(f"Unsafe output directory: {raw}")
    supplied = pathlib.Path(os.path.expanduser(raw))
    if supplied.is_absolute():
        lexical_directory = _absolute_lexical(supplied)
        lexical_root = _absolute_lexical(pathlib.Path(project_root).expanduser())
        directory = (
            root / lexical_directory.relative_to(lexical_root)
            if _within(lexical_directory, lexical_root)
            else lexical_directory
        )
    else:
        directory = _absolute_lexical(root / supplied)
    allowed_roots = [root / "runs/NTL-R09", root / "research/NTL-R09"]
    if directory not in allowed_roots:
        raise ValueError("Attempt directories must be allocated directly under runs/NTL-R09 or research/NTL-R09")
    if directory.exists():
        _component_walk(directory, root, require_exists=True, final_directory=True)
    elif not create:
        raise ValueError(f"Output root does not exist: {directory}")
    return root, directory


def allocate_attempt_dir(
    runs_dir: str | os.PathLike[str],
    prefix: str = "attempt",
    *,
    project_root: str | os.PathLike[str] = ".",
) -> pathlib.Path:
    """Create a fresh isolated attempt directory under an R09 output root."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", str(prefix)):
        raise ValueError("Attempt prefix must contain only letters, digits, underscore, or hyphen")
    root, output_root = _allowed_r09_directory(runs_dir, project_root=project_root, create=True)
    root_fd = _directory_fd_under_root(output_root, project_root=root, create=True)
    try:
        sequence = 0
        while True:
            name = f"{prefix}-{sequence:03d}"
            try:
                os.mkdir(name, mode=0o700, dir_fd=root_fd)
                os.fsync(root_fd)
                return output_root / name
            except FileExistsError:
                sequence += 1
    finally:
        os.close(root_fd)


def _target_for_write(
    path: str | os.PathLike[str], role: str, *, project_root: str | os.PathLike[str]
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    if role not in {
        "r09_registry_json", "r09_manifest_json", "r09_report_json", "r09_oof_parquet",
        "r09_fit_npz", "r09_track_a_cache_npz", "r09_track_b_scores_parquet",
    }:
        raise ValueError(f"Role {role!r} is not an R09 publication lane")
    target, allowed_root = _validate_artifact_path(
        path,
        role,
        project_root=project_root,
        require_exists=False,
        allow_missing_parents=True,
    )
    try:
        os.lstat(target)
    except FileNotFoundError:
        pass
    else:
        raise ValueError(f"Refusing to overwrite immutable artifact: {target}")
    return target, allowed_root, _project_root(project_root)


def _write_immutable_bytes(data: bytes, target: pathlib.Path, allowed_root: pathlib.Path, root: pathlib.Path) -> str:
    digest = hashlib.sha256(data).hexdigest()
    parent = target.parent
    parent_fd = _directory_fd_under_root(parent, project_root=root, create=True)
    temp_name = f".r09-tmp-{os.getpid()}-{time.time_ns()}.part"
    descriptor: int | None = None
    try:
        descriptor = os.open(
            temp_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=parent_fd,
        )
        offset = 0
        while offset < len(data):
            written = os.write(descriptor, data[offset:])
            if written <= 0:
                raise OSError("Short write while publishing immutable artifact")
            offset += written
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        try:
            os.stat(target.name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise ValueError(f"Refusing to overwrite immutable artifact: {target}")
        # link() publishes only if the destination is absent; the .part file is
        # intentionally retained because this module never removes artifacts.
        os.link(temp_name, target.name, src_dir_fd=parent_fd, dst_dir_fd=parent_fd, follow_symlinks=False)
        os.fsync(parent_fd)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)
    return digest


def _encode_json_object(value: Any) -> bytes:
    if not isinstance(value, Mapping):
        raise ValueError("Immutable JSON publication requires an object mapping")
    stamped = dict(value)
    stamped["scope_tag"] = SCOPE_TAG
    stamped["submission_clearance"] = SUBMISSION_CLEARANCE
    try:
        return (json.dumps(stamped, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"JSON output is not serializable: {exc}") from exc


def write_immutable_json(
    path: str | os.PathLike[str],
    value: Any,
    role: str = "r09_report_json",
    *,
    project_root: str | os.PathLike[str] = ".",
) -> str:
    target, allowed_root, root = _target_for_write(path, role, project_root=project_root)
    return _write_immutable_bytes(_encode_json_object(value), target, allowed_root, root)


def write_immutable_npz(
    path: str | os.PathLike[str],
    arrays: Mapping[str, Any],
    role: str = "r09_fit_npz",
    *,
    project_root: str | os.PathLike[str] = ".",
    compressed: bool = True,
) -> str:
    target, allowed_root, root = _target_for_write(path, role, project_root=project_root)
    if not isinstance(arrays, Mapping) or not arrays:
        raise ValueError("NPZ publication requires a non-empty mapping")
    numeric: dict[str, np.ndarray] = {}
    for name, values in arrays.items():
        array = np.asarray(values)
        if array.dtype.hasobject or not (np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_)):
            raise ValueError(f"NPZ array {name!r} must have a non-object numeric dtype")
        numeric[str(name)] = array
    buffer = io.BytesIO()
    writer = np.savez_compressed if compressed else np.savez
    writer(buffer, **numeric)
    return _write_immutable_bytes(buffer.getvalue(), target, allowed_root, root)


def write_immutable_parquet(
    path: str | os.PathLike[str],
    frame: pd.DataFrame,
    role: str = "r09_oof_parquet",
    *,
    project_root: str | os.PathLike[str] = ".",
) -> str:
    target, allowed_root, root = _target_for_write(path, role, project_root=project_root)
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Parquet publication requires a DataFrame")
    buffer = io.BytesIO()
    try:
        frame.to_parquet(buffer, index=False)
    except Exception as exc:
        raise ValueError(f"Could not serialize Parquet output: {exc}") from exc
    return _write_immutable_bytes(buffer.getvalue(), target, allowed_root, root)


def _query_output(
    args: Sequence[str], query_fn: Callable[[Sequence[str]], Any] | Mapping[str, Any] | None
) -> str:
    if query_fn is None:
        result = subprocess.run(["nvidia-smi", *args], check=True, capture_output=True, text=True)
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
    return [[part.strip() for part in row] for row in csv.reader(io.StringIO(output)) if row]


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
    in_flight: bool = False,
    authorized_gpu_ids: Iterable[int] = (4,),
) -> dict[str, Any]:
    """Check live GPU state before launch or while R09 owns an active allocation."""
    gpu_id = int(gpu_id)
    authorized = {int(value) for value in authorized_gpu_ids}
    result: dict[str, Any] = {
        "gpu_id": gpu_id,
        "safe": False,
        "status": "OCCUPIED_UNSAFE",
        "memory_used_mib": None,
        "utilization_gpu": None,
        "gpu_uuid": None,
        "active_processes": [],
        "ignored_small_processes": [],
        "competing_processes": [],
        "in_flight": bool(in_flight),
        "own_allocated_mib": 0,
        "non_own_memory_mib": None,
        "reason": "GPU state has not been verified",
    }
    if gpu_id in _PERMANENTLY_EXCLUDED_GPUS or gpu_id not in _ALLOWED_PHYSICAL_GPUS or gpu_id not in authorized:
        result["reason"] = f"Physical GPU {gpu_id} is not explicitly authorized for R09"
        return result
    if int(max_used_mib) < 1 or int(stub_exempt_mib) < 0:
        raise ValueError("GPU memory thresholds are invalid")
    stats_args = ("--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader,nounits")
    uuid_args = ("--query-gpu=index,uuid", "--format=csv,noheader,nounits")
    apps_args = ("--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits")
    try:
        gpu_rows = _csv_rows(_query_output(stats_args, query_fn))
        uuid_rows = _csv_rows(_query_output(uuid_args, query_fn))
        app_rows = _csv_rows(_query_output(apps_args, query_fn))
        gpu_stats = {int(row[0]): (_memory_value(row[1]), _memory_value(row[2])) for row in gpu_rows if len(row) >= 3}
        uuid_by_gpu = {int(row[0]): row[1] for row in uuid_rows if len(row) >= 2}
        if gpu_id not in gpu_stats or gpu_id not in uuid_by_gpu:
            result["reason"] = f"GPU {gpu_id} is absent from live nvidia-smi inventory"
            return result
        memory_used, utilization = gpu_stats[gpu_id]
        gpu_uuid = uuid_by_gpu[gpu_id]
        if own_pids is None:
            owned_pids = {os.getpid()} if in_flight else set()
        else:
            owned_pids = {int(pid) for pid in own_pids}
        child_pid_set = {int(pid) for pid in (child_pids or ())}
        ignored_pids = owned_pids | child_pid_set
        active: list[dict[str, Any]] = []
        ignored_small: list[dict[str, Any]] = []
        competing: list[dict[str, Any]] = []
        own_allocated_mib = 0
        for row in app_rows:
            if len(row) < 4 or row[0] != gpu_uuid:
                continue
            try:
                pid = int(row[1])
            except ValueError:
                pid = -1
            used = _memory_value(row[3])
            record = {"gpu_uuid": row[0], "pid": pid, "process_name": row[2], "used_memory_mib": used}
            active.append(record)
            if pid in ignored_pids:
                own_allocated_mib += used
                continue
            if used < int(stub_exempt_mib):
                ignored_small.append(record)
            else:
                competing.append(record)
        non_own_memory_mib = max(0, memory_used - own_allocated_mib)
        memory_for_gate = non_own_memory_mib if in_flight else memory_used
        safe = memory_for_gate < int(max_used_mib) and not competing
        result.update(
            {
                "safe": safe,
                "status": "SAFE" if safe else "OCCUPIED_UNSAFE",
                "memory_used_mib": memory_used,
                "utilization_gpu": utilization,
                "gpu_uuid": gpu_uuid,
                "active_processes": active,
                "ignored_small_processes": ignored_small,
                "competing_processes": competing,
                "own_allocated_mib": own_allocated_mib,
                "non_own_memory_mib": non_own_memory_mib,
                "reason": (
                    "GPU has safe non-own memory and no competing compute process"
                    if safe and in_flight
                    else "GPU is below pre-launch memory limit with no competing compute process"
                    if safe
                    else "Non-own GPU memory limit reached or a foreign competing compute process is present"
                    if in_flight
                    else "GPU memory limit reached or a competing compute process is present"
                ),
            }
        )
        return result
    except Exception as exc:
        result["reason"] = f"Could not verify GPU safety: {exc}"
        result["error"] = type(exc).__name__
        return result


def _set_cpu_thread_limits(threads: int, *, require_threadpool_limit: bool = False) -> dict[str, Any]:
    global _ACTIVE_THREADPOOL_LIMITER
    applied = max(1, min(16, int(threads)))
    value = str(applied)
    environment: dict[str, str] = {}
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = value
        environment[name] = value
    result: dict[str, Any] = {
        "requested_threads": int(threads),
        "applied_threads": applied,
        "environment": environment,
        "torch_set_num_threads": False,
        "threadpoolctl_available": False,
        "threadpool_limits_applied": False,
        "threadpoolctl_pools": [],
    }
    try:
        import torch

        torch.set_num_threads(applied)
        result["torch_set_num_threads"] = True
    except Exception as exc:
        result["torch_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import threadpoolctl

        _ACTIVE_THREADPOOL_LIMITER = threadpoolctl.threadpool_limits(limits=applied)
        result["threadpoolctl_available"] = True
        result["threadpool_limits_applied"] = True
        info = getattr(threadpoolctl, "threadpool_info", None)
        if callable(info):
            result["threadpoolctl_pools"] = [
                {key: pool.get(key) for key in ("user_api", "internal_api", "prefix", "num_threads") if key in pool}
                for pool in info()
            ]
    except ImportError:
        result["threadpoolctl_error"] = "threadpoolctl is unavailable"
    except Exception as exc:
        result["threadpoolctl_error"] = f"{type(exc).__name__}: {exc}"
    if require_threadpool_limit and not result["threadpool_limits_applied"]:
        raise RuntimeError("R09 requires threadpoolctl to enforce the CPU thread limit")
    return result


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def select_r09_device(
    preferred_gpu: int = 4,
    *,
    fallback_cpu_threads: int = 16,
    allow_cuda: bool = True,
    require_threadpool_limit: bool = False,
    query_fn: Callable[[Sequence[str]], Any] | Mapping[str, Any] | None = None,
    authorized_gpu_ids: Iterable[int] = (4,),
) -> dict[str, Any]:
    """Select an explicitly authorized live GPU or a capped CPU fallback."""
    if not 1 <= int(fallback_cpu_threads) <= 16:
        raise ValueError("fallback_cpu_threads must be between 1 and 16")
    prior_cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    safety = check_gpu_safety(
        preferred_gpu,
        query_fn=query_fn,
        authorized_gpu_ids=authorized_gpu_ids,
    ) if allow_cuda else {"safe": False, "reason": "CUDA is disabled by caller"}
    limits = _set_cpu_thread_limits(
        fallback_cpu_threads,
        require_threadpool_limit=require_threadpool_limit,
    )
    if allow_cuda and safety.get("safe"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(int(preferred_gpu))
        if _cuda_available():
            return {
                "device": "cuda:0",
                "physical_gpu": int(preferred_gpu),
                "cuda_visible_devices": str(int(preferred_gpu)),
                "cpu_threads": int(limits["applied_threads"]),
                "threadpool_limit_state": limits,
                "gpu_safety": safety,
            }
    if prior_cuda_visible is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = prior_cuda_visible
    return {
        "device": "cpu",
        "physical_gpu": None,
        "cuda_visible_devices": None,
        "cpu_threads": int(limits["applied_threads"]),
        "threadpool_limit_state": limits,
        "gpu_safety": safety,
    }


class ComputeContentionError(RuntimeError):
    """Recoverable stop signal when an authorized R09 GPU becomes unsafe."""

    def __init__(self, status: Mapping[str, Any]):
        self.status = dict(status)
        super().__init__(f"GPU {self.status.get('gpu_id')} became unsafe: {self.status.get('reason')}")


class ContentionMonitor:
    """Poll GPU contention at fit boundaries and at the configured interval."""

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
        in_flight: bool = False,
        authorized_gpu_ids: Iterable[int] = (4,),
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.gpu_id = int(gpu_id)
        self.max_used_mib = int(max_used_mib)
        self.stub_exempt_mib = int(stub_exempt_mib)
        self.query_fn = query_fn
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.own_pids = {os.getpid()} if own_pids is None else {int(pid) for pid in own_pids}
        self.child_pids = {int(pid) for pid in (child_pids or ())}
        self.in_flight = bool(in_flight)
        self.authorized_gpu_ids = tuple(int(gpu) for gpu in authorized_gpu_ids)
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
            in_flight=self.in_flight,
            authorized_gpu_ids=self.authorized_gpu_ids,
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


def _open_parent_for_append(target: pathlib.Path, *, project_root: pathlib.Path) -> int:
    return _directory_fd_under_root(target.parent, project_root=project_root, create=True)


def record_resource_event(
    ledger_path: str | os.PathLike[str],
    event_dict: Mapping[str, Any],
    *,
    project_root: str | os.PathLike[str] = ".",
) -> str:
    """Append one stamped JSONL event to the R09 resource ledger."""
    if pathlib.Path(os.fspath(ledger_path)).name != "resource_ledger.json":
        raise ValueError("Resource events must append to resource_ledger.json")
    if not isinstance(event_dict, Mapping):
        raise ValueError("Resource event must be a mapping")
    target, allowed_root = _validate_artifact_path(
        ledger_path,
        "r09_manifest_json",
        project_root=project_root,
        require_exists=False,
        allow_missing_parents=True,
    )
    root = _project_root(project_root)
    stamped = dict(event_dict)
    stamped["scope_tag"] = SCOPE_TAG
    stamped["submission_clearance"] = SUBMISSION_CLEARANCE
    payload = (json.dumps(stamped, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    parent_fd = _open_parent_for_append(target, project_root=root)
    descriptor: int | None = None
    try:
        descriptor = os.open(
            target.name,
            os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
            0o600,
            dir_fd=parent_fd,
        )
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ValueError("Resource ledger is not a regular file")
        offset = 0
        while offset < len(payload):
            written = os.write(descriptor, payload[offset:])
            if written <= 0:
                raise OSError("Short append while recording resource event")
            offset += written
        os.fsync(descriptor)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        os.close(parent_fd)
    return hashlib.sha256(payload).hexdigest()


def _canonical_r09_oof(dev: pd.DataFrame, frame: pd.DataFrame, *, name: str) -> pd.DataFrame:
    from whatsllm.experiments.r08 import factorial

    aligned = factorial._align_oof_frame(dev, frame, source=name)
    if len(aligned) != 900:
        raise ValueError(f"Archived {name} OOF must contain all 900 Dev rows")
    return aligned


def verify_r09_archived_anchors(
    project_root: str | os.PathLike[str] = ".",
) -> dict[str, Any]:
    """Replay R07 pools and archived R08 rows only from hash-verified OOFs."""
    from whatsllm.experiments.r08 import factorial

    root = _project_root(project_root)
    replay = factorial.verify_archived_r07_replay(root)
    if replay.get("status") != "ARCHIVED_REPLAY_VERIFIED":
        raise ValueError("R07 archived replay did not return a verified status")
    dev = replay["dev"].copy()
    if "model" not in dev and "label" in dev:
        dev["model"] = dev["label"].astype(str)
    if "fold" not in dev and "r06_dev_fold" in dev:
        dev["fold"] = pd.to_numeric(dev["r06_dev_fold"], errors="raise").astype(int)

    row_ids = {
        "Row06": "r08_06_f1_f2_no14b_learned",
        "Row08": "r08_08_f2_uniform_n_raw",
        "Row09": "r08_09_f2_learned",
        "Row10": "r08_10_n_whole_soft_nap",
    }
    manifest_paths: dict[tuple[str, int], pathlib.Path] = {}
    for row_name, config_id in row_ids.items():
        for fold in range(5):
            manifest_path = pathlib.Path(
                f"runs/NTL-R08/attempt-00/oof/{config_id}/seed-20261207/fold-{fold}.manifest.json"
            )
            manifest_paths[(row_name, fold)] = validate_artifact_path(
                manifest_path, "r08_manifest_json", project_root=root
            )
    manifests: dict[tuple[str, int], Mapping[str, Any]] = {}
    for key, path in manifest_paths.items():
        value = load_validated_json(path, "r08_manifest_json", project_root=root)
        if not isinstance(value, Mapping) or value.get("schema_version") != "ntl_r08_fit_oof_manifest_v1":
            raise ValueError(f"Invalid archived R08 OOF manifest for {key}")
        if value.get("split_sha256") != R06_SPLIT_SHA256 or int(value.get("fold", -1)) != key[1]:
            raise ValueError(f"Archived R08 OOF manifest split/fold mismatch for {key}")
        manifests[key] = value

    manifest_entries: list[tuple[str, int, pathlib.Path, str]] = []
    validated_oofs: dict[tuple[str, int], pathlib.Path] = {}
    for key, manifest in manifests.items():
        artifacts = manifest.get("artifacts")
        if not isinstance(artifacts, list) or len(artifacts) != 1 or not isinstance(artifacts[0], Mapping):
            raise ValueError(f"Archived R08 OOF manifest artifact list is invalid for {key}")
        record = artifacts[0]
        if record.get("role") != "r08_oof_parquet":
            raise ValueError(f"Archived R08 OOF manifest role mismatch for {key}")
        digest = _require_sha(record.get("sha256"), source=f"R08 {key} OOF")
        manifest_entries.append((key[0], key[1], pathlib.Path(str(record.get("path", ""))), digest))
    for row_name, fold, path, digest in manifest_entries:
        validated_oofs[(row_name, fold)] = validate_artifact_path(path, "r08_oof_parquet", project_root=root)

    rows: dict[str, pd.DataFrame] = {}
    hashes: dict[str, str] = {}
    for row_name in row_ids:
        parts: list[pd.DataFrame] = []
        for fold in range(5):
            path = validated_oofs[(row_name, fold)]
            expected = next(item[3] for item in manifest_entries if item[0] == row_name and item[1] == fold)
            part = load_validated_parquet(path, "r08_oof_parquet", project_root=root, expected_sha256=expected)
            if "fold" not in part.columns or "fold" not in dev.columns:
                raise ValueError(f"Archived {row_name} fold-{fold} OOF is missing fold identity")
            expected_fold_rows = dev.loc[pd.to_numeric(dev["fold"], errors="coerce").eq(fold)]
            aligned = factorial._align_oof_frame(expected_fold_rows, part, source=f"{row_name}/fold-{fold}")
            if len(aligned) != 180:
                raise ValueError(f"Archived {row_name} fold-{fold} OOF must contain 180 rows")
            actual_folds = pd.to_numeric(aligned["fold"], errors="coerce")
            # OOF files record the held-out fold; the common aligner preserves it.
            if actual_folds.notna().any() and not actual_folds.eq(fold).all():
                raise ValueError(f"Archived {row_name} OOF contains predictions from a different fold")
            parts.append(aligned)
            hashes[f"{row_name}/fold-{fold}"] = expected
        joined = pd.concat(parts, ignore_index=True)
        if joined["id"].astype(str).duplicated().any() or len(joined) != 900:
            raise ValueError(f"Archived {row_name} OOF has duplicate or incomplete rows")
        rows[row_name] = canonical_row_order(joined)

    r07_metrics = replay["metrics"]
    expected_r07 = {"7g": 371, "B8": 384, "C9": 406}
    for name, hits in expected_r07.items():
        item = r07_metrics[name]
        if int(item["exact_hits"]) != hits:
            raise ValueError(f"Archived R07 {name} anchor mismatch")
    if not np.isclose(
        float(r07_metrics["C9"]["multi_class_log_loss"]),
        1.6987145069241831,
        atol=1e-12,
        rtol=0.0,
    ):
        raise ValueError("Archived R07 C9 log-loss anchor mismatch")

    metrics: dict[str, Any] = {name: r07_metrics[name] for name in expected_r07}
    for name, frame in rows.items():
        aligned = _canonical_r09_oof(dev, frame, name=name)
        probs = factorial._extract_probability_columns(aligned)
        metrics[name] = factorial._metric_summary(dev, probs, name)
    row10_probs = factorial._extract_probability_columns(rows["Row10"])
    row10_b8_probs = factorial.logpool_probs([*replay["b8_voters"], row10_probs], eps=1e-12)
    metrics["Row10+B8"] = factorial._metric_summary(dev, row10_b8_probs, "Row10+B8")
    if int(metrics["Row10+B8"]["exact_hits"]) != 411:
        raise ValueError("Archived R08 Row10+B8 hit anchor mismatch")
    if not np.isclose(float(metrics["Row10+B8"]["multi_class_log_loss"]), ROW10_B8_LL_PIN, atol=1e-12, rtol=0.0):
        raise ValueError("Archived R08 Row10+B8 log-loss anchor mismatch")
    return {
        "status": "ARCHIVED_R09_ANCHORS_VERIFIED",
        "metrics": metrics,
        "probabilities": {
            **replay["probabilities"],
            **{name: factorial._extract_probability_columns(frame) for name, frame in rows.items()},
            "Row10+B8": row10_b8_probs,
        },
        "oof_frames": rows,
        "sha256": hashes,
        "r07_replay_sha256": replay["sha256"],
        "dev": dev,
    }


__all__ = [
    "ArtifactRole",
    "BACKBONE_ORDER",
    "BACKBONE_SPECS",
    "ContentionMonitor",
    "ComputeContentionError",
    "DEPTH_LABELS",
    "FAMILY_MAP",
    "LABELS",
    "LABEL_TO_IDX",
    "NUM_CLASSES",
    "POOL_LABELS",
    "R06_SPLIT_SHA256",
    "R08_BUNDLE_SHA256",
    "R09_ARTIFACT_ROLES",
    "R09_DESIGN_MEMO_SHA256",
    "ROW10_B8_LL_PIN",
    "SCOPE_TAG",
    "SUBMISSION_CLEARANCE",
    "allocate_attempt_dir",
    "canonical_row_order",
    "check_gpu_safety",
    "compute_d2_class_weights",
    "hash_and_read_bytes",
    "load_r09_registry",
    "load_validated_json",
    "load_validated_npy",
    "load_validated_npz",
    "load_validated_parquet",
    "open_validated_regular_binary",
    "record_resource_event",
    "select_r09_device",
    "validate_artifact_path",
    "validate_manifest_entries",
    "verify_and_load_r07_cache",
    "verify_r09_archived_anchors",
    "verify_split_and_admission_r09",
    "write_immutable_json",
    "write_immutable_npz",
    "write_immutable_parquet",
]
