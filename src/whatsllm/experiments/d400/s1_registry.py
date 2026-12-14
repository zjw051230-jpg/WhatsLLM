"""Integrity checks for the locked NTL-D400-S1 registry and runtime bindings.

The checked-in registry is immutable and has null runtime slots. Runtime copies may
fill those slots, but a digest is never treated as permission by itself. A separate,
explicit authorization document must exist and bind the same experiment evidence.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping


EXPECTED_SCIENTIFIC_SHA256 = "cb3dc2a3dd338961de32e7ed73325f0417b9578d36c612e718645f1a88a96d62"
EXPECTED_RUNTIME_FIELDS = (
    "s1_snapshot_sha256",
    "s1_manifest_sha256",
    "s1_nested_tiers_sha256",
    "s1_run_matrix_sha256",
    "training_authorization_sha256",
    "execution_lock_sha256",
    "sealed_predictions_manifest_sha256",
    "scoring_authorization_sha256",
)
HEX_256_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_ROOT = Path(__file__).resolve().parents[4]
LOCKED_REGISTRY_PATH = REPO_ROOT / "research/NTL-D400/S1/S1_REGISTRY.json"
DEFAULT_AUTHORIZATION_PATHS = {
    "training": REPO_ROOT / "research/NTL-D400/S1/TRAINING_AUTHORIZATION.json",
    "scoring": REPO_ROOT / "research/NTL-D400/S1/SCORING_AUTHORIZATION.json",
}


class RegistryError(ValueError):
    """Raised whenever a registry or its runtime evidence fails closed."""


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RegistryError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise RegistryError(f"non-finite JSON number is forbidden: {value}")


def _reject_nonfinite_values(value: Any, where: str = "$") -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise RegistryError(f"non-finite number at {where}")
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_nonfinite_values(item, f"{where}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _reject_nonfinite_values(item, f"{where}[{index}]")


def strict_json_loads(raw: str | bytes) -> Any:
    """Decode JSON while rejecting duplicate keys and all non-finite numbers."""
    try:
        value = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_constant,
        )
    except RegistryError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise RegistryError(f"invalid JSON: {exc}") from exc
    _reject_nonfinite_values(value)
    return value


def canonical_json_bytes(value: Any) -> bytes:
    """Return the registry's canonical UTF-8 representation."""
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise RegistryError(f"cannot canonicalize JSON value: {exc}") from exc


def scientific_projection(registry: Mapping[str, Any]) -> dict[str, Any]:
    """Return the locked scientific projection, excluding only the signed slots."""
    if not isinstance(registry, Mapping):
        raise RegistryError("registry must be a JSON object")
    fields = registry.get("allowed_runtime_fill_fields")
    if not isinstance(fields, list) or tuple(fields) != EXPECTED_RUNTIME_FIELDS:
        raise RegistryError("runtime fill allowlist is missing, reordered, or altered")
    missing = [name for name in EXPECTED_RUNTIME_FIELDS if name not in registry]
    if missing:
        raise RegistryError(f"runtime fields missing: {', '.join(missing)}")
    if "s1_scientific_config_sha256" not in registry:
        raise RegistryError("scientific configuration digest is missing")
    return {
        key: value
        for key, value in registry.items()
        if key != "s1_scientific_config_sha256" and key not in EXPECTED_RUNTIME_FIELDS
    }


def verify_scientific_projection(registry: Mapping[str, Any]) -> str:
    """Verify the canonical projection against the independently pinned digest."""
    if registry.get("s1_scientific_config_sha256") != EXPECTED_SCIENTIFIC_SHA256:
        raise RegistryError("scientific configuration digest does not match the pinned value")
    projection = scientific_projection(registry)
    actual = hashlib.sha256(canonical_json_bytes(projection)).hexdigest()
    if actual != EXPECTED_SCIENTIFIC_SHA256:
        raise RegistryError("canonical scientific projection SHA-256 mismatch")
    return actual


def _read_registry(path: str | Path, *, require_null_slots: bool) -> dict[str, Any]:
    source = Path(path)
    try:
        raw = source.read_bytes()
    except OSError as exc:
        raise RegistryError(f"cannot read registry: {exc}") from exc
    value = strict_json_loads(raw)
    if not isinstance(value, dict):
        raise RegistryError("registry root must be a JSON object")
    verify_scientific_projection(value)
    if require_null_slots:
        for name in EXPECTED_RUNTIME_FIELDS:
            if name not in value or value[name] is not None:
                raise RegistryError(f"locked registry slot must be present and null: {name}")
    return value


def load_locked_registry(path: str | Path | None = None) -> dict[str, Any]:
    """Load the original locked registry and require all eight slots to be null."""
    return _read_registry(path or LOCKED_REGISTRY_PATH, require_null_slots=True)


def load_runtime_registry(path: str | Path) -> dict[str, Any]:
    """Load a runtime copy after checking its unchanged scientific projection."""
    return _read_registry(path, require_null_slots=False)


def _authorization_document(
    path: Path,
    *,
    kind: str,
    expected_digest: str,
    registry: Mapping[str, Any],
) -> dict[str, Any]:
    if not path.is_file():
        raise RegistryError(f"explicit {kind} authorization document is missing")
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise RegistryError(f"cannot read {kind} authorization document: {exc}") from exc
    if hashlib.sha256(raw).hexdigest() != expected_digest:
        raise RegistryError(f"{kind} authorization document digest mismatch")
    document = strict_json_loads(raw)
    if not isinstance(document, dict):
        raise RegistryError(f"{kind} authorization document must be a JSON object")
    expected_action = "train" if kind == "training" else "score"
    actions = document.get("authorized_actions")
    if (
        document.get("experiment_id") != "NTL-D400-S1"
        or document.get("decision") != "APPROVED"
        or not isinstance(actions, list)
        or expected_action not in actions
    ):
        raise RegistryError(f"{kind} authorization is not explicit or does not cover this action")
    scope = document.get("scope")
    if not isinstance(scope, dict):
        raise RegistryError(f"{kind} authorization has no evidence scope")
    arms = scope.get("arms")
    valid_arms = {"D0", "D50", "D100", "D200", "D400"}
    if (
        not isinstance(arms, list)
        or not arms
        or any(not isinstance(arm, str) or arm not in valid_arms for arm in arms)
        or len(set(arms)) != len(arms)
        or "D0" not in arms
    ):
        raise RegistryError(f"{kind} authorization must explicitly name its S1 arms")
    admitted_n = scope.get("admitted_N")
    d0_only = scope.get("d0_only")
    primary_tier = scope.get("primary_tier")
    if isinstance(admitted_n, bool) or not isinstance(admitted_n, int) or admitted_n < 0:
        raise RegistryError(f"{kind} authorization must bind the admitted prompt count")
    if not isinstance(d0_only, bool):
        raise RegistryError(f"{kind} authorization must state whether it is D0-only")
    if d0_only:
        if arms != ["D0"] or primary_tier is not None:
            raise RegistryError(f"{kind} D0-only authorization has an inconsistent arm scope")
    else:
        if (
            not isinstance(primary_tier, str)
            or primary_tier not in {"D50", "D100", "D200", "D400"}
            or primary_tier not in arms
            or int(primary_tier[1:]) > admitted_n
        ):
            raise RegistryError(f"{kind} authorization has no feasible admitted primary tier")
    for name in ("s1_snapshot_sha256", "s1_manifest_sha256", "s1_run_matrix_sha256"):
        if scope.get(name) != registry.get(name):
            raise RegistryError(f"{kind} authorization scope mismatch: {name}")
    if kind == "scoring" and scope.get("sealed_predictions_manifest_sha256") != registry.get(
        "sealed_predictions_manifest_sha256"
    ):
        raise RegistryError("scoring authorization does not bind the sealed predictions manifest")
    return document


def verify_runtime_bindings(
    registry: Mapping[str, Any],
    require_scoring: bool = False,
    *,
    authorization_documents: Mapping[str, str | Path] | None = None,
) -> bool:
    """Verify required evidence digests and separate explicit authorization documents.

    The first six runtime slots and a matching training authorization document are
    required before fitting. Scoring additionally requires both final slots and an
    explicit scoring authorization bound to the sealed-prediction manifest.
    """
    verify_scientific_projection(registry)
    if tuple(registry.get("allowed_runtime_fill_fields", ())) != EXPECTED_RUNTIME_FIELDS:
        raise RegistryError("runtime registry allowlist is not exact")
    required = EXPECTED_RUNTIME_FIELDS if require_scoring else EXPECTED_RUNTIME_FIELDS[:6]
    for name in required:
        value = registry.get(name)
        if not isinstance(value, str) or HEX_256_RE.fullmatch(value) is None:
            raise RegistryError(f"runtime binding is missing or invalid: {name}")

    paths = dict(DEFAULT_AUTHORIZATION_PATHS)
    if authorization_documents is not None:
        paths.update({key: Path(value) for key, value in authorization_documents.items()})
    if "training" not in paths or (require_scoring and "scoring" not in paths):
        raise RegistryError("authorization document path mapping is incomplete")
    training_document = _authorization_document(
        Path(paths["training"]),
        kind="training",
        expected_digest=str(registry["training_authorization_sha256"]),
        registry=registry,
    )
    if require_scoring:
        scoring_document = _authorization_document(
            Path(paths["scoring"]),
            kind="scoring",
            expected_digest=str(registry["scoring_authorization_sha256"]),
            registry=registry,
        )
        training_scope = training_document["scope"]
        scoring_scope = scoring_document["scope"]
        for name in ("admitted_N", "arms", "d0_only", "primary_tier"):
            if training_scope.get(name) != scoring_scope.get(name):
                raise RegistryError(f"scoring authorization scope differs from training: {name}")
    return True
