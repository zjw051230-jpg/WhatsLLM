"""Fail-closed D0/D1 sparse training interface for NTL-R05B-DATA01.

D0 fits only each official Dev outer-training fold.  D1 adds an admitted,
strictly complete public candidate pool at a 0.5 per-row domain weight.  The
public candidate is never opened unless its manifest says ``ADMITTED`` and its
file hash and row/group contracts pass.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from ...baselines.common import (
    SPLIT_MANIFEST_PATH,
    SPLIT_PATH,
    TRAIN_PATH,
    protocol_config,
)
from ...baselines.features import FoldSparseFeaturePipeline
from ...baselines.m2_sparse import _ordered_probabilities, _pipeline_for
from ...lockbox import authenticate_split, load_dev_only
from ...metrics import paired_prompt_cluster_bootstrap
from ...schema import CANONICAL_LABELS
from ...split import PROJECT_ROOT


EXPERIMENT_ID = "B03_combined_sparse_xrtok_lr"
OUTPUT_DIR = PROJECT_ROOT / "data/curated/NTL-R05B-DATA01"
DEFAULT_MANIFEST = OUTPUT_DIR / "admission_manifest.json"
DEFAULT_CANDIDATE = OUTPUT_DIR / "passages_clean_new_candidate.parquet"
PROVIDER_ROUTE_ALLOWLIST = frozenset({"anthropic", "openai", "google", "openrouter"})
OFFICIAL_DOMAIN_WEIGHT = 1.0
EXTERNAL_DOMAIN_WEIGHT = 0.5
GLOBAL_SEED = 20261207
BOOTSTRAP_RESAMPLES = 2000
_BUNDLE_SEAL = object()


@dataclass(frozen=True, init=False)
class _VerifiedCandidateBundle:
    """Gate-issued proof binding approved manifest and unchanged candidate rows."""

    candidate: pd.DataFrame = field(repr=False, compare=False)
    manifest: dict[str, Any] = field(repr=False, compare=False)
    candidate_sha256: str
    verified: bool
    training_scope: str
    competition_submission_scope_status: str
    _frame_fingerprint: str = field(repr=False, compare=False)
    _manifest_fingerprint: str = field(repr=False, compare=False)
    _seal: object = field(repr=False, compare=False)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("verified candidate bundles are issued only by require_admitted_candidate")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _manifest_fingerprint(manifest: Mapping[str, Any]) -> str:
    payload = json.dumps(manifest, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _strict_json_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject duplicate and normalization-colliding keys in every JSON object."""
    parsed: dict[str, Any] = {}
    exact_keys: set[str] = set()
    normalized_keys: dict[str, str] = {}
    for key, value in pairs:
        if key in exact_keys:
            raise PermissionError(f"duplicate JSON object key: {key!r}")
        normalized_key = key.strip().casefold()
        if normalized_key in normalized_keys:
            raise PermissionError(
                "JSON object keys collide after stripped/casefolded normalization: "
                f"{normalized_keys[normalized_key]!r} and {key!r}"
            )
        exact_keys.add(key)
        normalized_keys[normalized_key] = key
        parsed[key] = value
    return parsed


def _candidate_frame_fingerprint(candidate: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    schema = [(str(column), str(dtype)) for column, dtype in zip(candidate.columns, candidate.dtypes)]
    digest.update(json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    hashes = pd.util.hash_pandas_object(candidate, index=True, categorize=True).to_numpy(dtype=np.uint64)
    digest.update(hashes.astype("<u8", copy=False).tobytes())
    return digest.hexdigest()


_REQUIRED_APPROVALS = {
    "controller_admission_approval": "GRANTED",
    "competition_rules_clearance": "VERIFIED",
    "upstream_provider_terms_clearance": "VERIFIED",
    "license_and_dataset_card_metadata": "VERIFIED",
    "row_level_generation_provenance": "VERIFIED",
}
_REJECTED_CHECKLIST_MARKERS = frozenset(
    {"denied", "rejected", "unknown", "pending", "not_granted", "missing_local_or_unknown"}
)
_EXACT_LOCAL_RESEARCH_CHECKLIST = {
    "candidate_sha256_matches_data01_curated_asset": True,
    "controller_conditional_research_approval": "GRANTED",
    "kaggle_overview_and_rules_2_6_a_public_external_data_verified": "VERIFIED",
    "kaggle_staff_discussion_752084_community_datasets_and_gemini37_verified": "VERIFIED",
    "model_identity_vertex_gemini37_and_dated_gpt55_zero_kaggle_proxy": "VERIFIED",
    "non_generative_local_classifier_research_scope_only": True,
    "original_publisher_cc_by_4_0_split_new_verified": "VERIFIED",
    "r03_quarantine_and_zero_official_overlap_verified": True,
    "user_local_research_training_authorization": "GRANTED",
}


def _assert_manifest_authorizes_training(manifest: Mapping[str, Any]) -> None:
    if (
        manifest.get("admission_status") == "ADMITTED_LOCAL_RESEARCH_ONLY"
        or manifest.get("local_research_scope_status") == "ADMITTED_LOCAL_RESEARCH_ONLY"
        or manifest.get("competition_submission_scope_status") == "NOT_SUBMISSION_CLEARED"
    ):
        raise PermissionError(
            "LOCAL_RESEARCH_ONLY / NOT_SUBMISSION_CLEARED manifests cannot authorize "
            "COMPETITION_SUBMISSION training"
        )
    if manifest.get("admission_status") != "ADMITTED":
        raise PermissionError("external candidate admission_status is not 'ADMITTED'")
    if manifest.get("no_training_authorized") is not False:
        raise PermissionError("manifest must explicitly set no_training_authorized to false")
    checklist = manifest.get("admission_gate_checklist")
    if not isinstance(checklist, Mapping):
        raise PermissionError("admission_gate_checklist is missing or invalid")
    occurrences: dict[str, list[Any]] = {key: [] for key in _REQUIRED_APPROVALS}

    def collect_required_keys(value: Any) -> None:
        if isinstance(value, Mapping):
            for key, nested in value.items():
                key_text = str(key)
                if key_text in occurrences:
                    occurrences[key_text].append(nested)
                collect_required_keys(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                collect_required_keys(nested)

    # Search the complete manifest. Every duplicate occurrence must agree;
    # no top-level or nested copy takes precedence over another.
    collect_required_keys(manifest)
    for key, expected in _REQUIRED_APPROVALS.items():
        values = occurrences[key]
        if not values or any(type(value) is not str or value != expected for value in values):
            raise PermissionError(f"every occurrence of {key} must equal {expected}")

    def validate_checklist(value: Any, *, key: str | None = None, in_verified: bool = False) -> None:
        if isinstance(value, Mapping):
            for child_key, nested in value.items():
                child_key_text = str(child_key)
                normalized_key = child_key_text.strip().casefold()
                if not normalized_key or normalized_key in _REJECTED_CHECKLIST_MARKERS:
                    raise PermissionError(f"unapproved admission checklist key: {child_key_text!r}")
                if normalized_key == "unverified":
                    if child_key != "unverified" or nested != {}:
                        raise PermissionError("unverified must be the exact key with an empty object value")
                    continue
                validate_checklist(
                    nested,
                    key=child_key_text,
                    in_verified=in_verified or child_key_text.casefold() == "verified",
                )
            return
        if isinstance(value, (list, tuple)):
            for nested in value:
                validate_checklist(nested, key=key, in_verified=in_verified)
            return
        if in_verified:
            if type(value) is not bool or value is not True:
                raise PermissionError("every entry inside verified must be strictly true")
            return
        if isinstance(value, (bool, np.bool_)):
            if value is not True:
                raise PermissionError("every boolean in admission_gate_checklist must be strictly true")
            if key in _REQUIRED_APPROVALS:
                raise PermissionError(f"{key} must use its explicit approved string value")
            return
        if value is None:
            raise PermissionError("null checklist values are not approved")
        if isinstance(value, str):
            if not value:
                raise PermissionError("empty checklist strings are not approved")
            if key in _REQUIRED_APPROVALS:
                expected = _REQUIRED_APPROVALS[key]
                if value != expected:
                    raise PermissionError(f"checklist value for {key} must equal {expected}")
                return
            if key == "controller_admission_approval":
                if value != "GRANTED":
                    raise PermissionError("controller_admission_approval must equal GRANTED")
                return
            if value != "VERIFIED":
                raise PermissionError(f"unrecognized checklist approval value for {key}: {value!r}")
            return
        raise PermissionError(f"unrecognized checklist leaf value for {key}: {value!r}")

    # The only permitted `unverified` entry is the exact key with an empty
    # object value; the recursive walk checks it at every checklist depth.
    validate_checklist(checklist)


def _assert_manifest_authorizes_local_research(manifest: Mapping[str, Any]) -> None:
    """Validate the narrow, non-submission DATA02 research authorization."""
    required_top_level = {
        "admission_status": "ADMITTED_LOCAL_RESEARCH_ONLY",
        "local_research_scope_status": "ADMITTED_LOCAL_RESEARCH_ONLY",
        "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
        "no_training_authorized": False,
        "no_submission_authorized": True,
    }
    for key, expected in required_top_level.items():
        value = manifest.get(key)
        if type(value) is not type(expected) or value != expected:
            raise PermissionError(f"local research manifest must set {key} to {expected!r}")

    gate = manifest.get("admission_gate_checklist")
    if not isinstance(gate, Mapping):
        raise PermissionError("admission_gate_checklist is missing or invalid")
    local = gate.get("local_research_checklist")
    if not isinstance(local, Mapping):
        raise PermissionError("local_research_checklist is missing or invalid")
    competition = gate.get("competition_submission_checklist")
    if not isinstance(competition, Mapping):
        raise PermissionError("competition_submission_checklist is missing or invalid")
    expected_keys = set(_EXACT_LOCAL_RESEARCH_CHECKLIST)
    observed_keys = set(local)
    if observed_keys != expected_keys:
        missing = sorted(expected_keys.difference(observed_keys))
        unexpected = sorted(observed_keys.difference(expected_keys))
        raise PermissionError(
            "local_research_checklist keys do not match the exact allowlist "
            f"(missing={missing}, unexpected={unexpected})"
        )
    for key, expected in _EXACT_LOCAL_RESEARCH_CHECKLIST.items():
        value = local[key]
        if type(expected) is bool:
            if value is not True:
                raise PermissionError(f"local_research_checklist {key} must be the boolean true")
        elif type(value) is not str or value != expected:
            raise PermissionError(f"local_research_checklist {key} must equal {expected!r}")

    def reject_false_submission_claims(value: Any) -> None:
        if isinstance(value, Mapping):
            for nested in value.values():
                reject_false_submission_claims(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                reject_false_submission_claims(nested)
        elif isinstance(value, str) and value.strip().casefold() in {"verified", "granted"}:
            raise PermissionError(
                "competition_submission_checklist cannot claim VERIFIED or GRANTED while scope is NOT_SUBMISSION_CLEARED"
            )

    reject_false_submission_claims(competition)


def _validate_candidate_admission_frame(candidate: pd.DataFrame) -> None:
    """Validate the rows after file integrity and authorization checks."""
    required = {"model", "text", "prompt_group", "provider_route", "rejection_reason"}
    missing = sorted(required.difference(candidate.columns))
    if missing:
        raise RuntimeError(f"candidate Parquet is missing admission fields: {missing}")
    if candidate.empty:
        raise RuntimeError("admitted candidate Parquet contains no rows")
    if candidate["prompt_group"].isna().any() or candidate["prompt_group"].astype(str).str.strip().eq("").any():
        raise RuntimeError("candidate rows contain missing prompt groups")
    if candidate["model"].isna().any() or not set(candidate["model"].astype(str)).issubset(CANONICAL_LABELS):
        raise RuntimeError("candidate rows contain noncanonical model labels")
    if not candidate["provider_route"].astype(str).isin(PROVIDER_ROUTE_ALLOWLIST).all():
        raise RuntimeError("candidate rows contain a provider_route outside the direct API allowlist")
    if not candidate["rejection_reason"].astype(str).eq("NONE").all():
        raise RuntimeError("candidate rows contain a non-NONE rejection_reason")
    if "original_row_id" in candidate and candidate["original_row_id"].astype(str).duplicated().any():
        raise RuntimeError("candidate rows contain duplicate original_row_id values")
    group_sizes = candidate.groupby("prompt_group", sort=False, dropna=False).size()
    group_labels = candidate.groupby("prompt_group", sort=False, dropna=False)["model"].agg(
        lambda values: set(values.astype(str))
    )
    invalid_groups = [
        str(group)
        for group in group_sizes.index
        if int(group_sizes.loc[group]) != len(CANONICAL_LABELS)
        or len(group_labels.loc[group]) != len(CANONICAL_LABELS)
        or group_labels.loc[group] != set(CANONICAL_LABELS)
    ]
    if invalid_groups:
        raise RuntimeError(f"candidate is not strictly balanced at prompt-group level ({len(invalid_groups)} invalid groups)")
    if not candidate["text"].map(lambda value: isinstance(value, str) and bool(value.strip())).all():
        raise RuntimeError("candidate rows contain empty or non-string text")


def _assert_verified_bundle(
    bundle: _VerifiedCandidateBundle,
    *,
    allowed_scope: str = "COMPETITION_SUBMISSION",
) -> None:
    if allowed_scope not in {"COMPETITION_SUBMISSION", "LOCAL_RESEARCH_ONLY"}:
        raise ValueError(f"unsupported candidate training scope: {allowed_scope!r}")
    if not isinstance(bundle, _VerifiedCandidateBundle):
        raise PermissionError("D1 requires a gate-issued _VerifiedCandidateBundle")
    if bundle._seal is not _BUNDLE_SEAL or bundle.verified is not True:
        raise PermissionError("candidate verification token is invalid or tampered")
    if not isinstance(bundle.manifest, dict):
        raise PermissionError("verified candidate token has no manifest object")
    if bundle.training_scope != allowed_scope:
        raise PermissionError(
            f"verified candidate scope {bundle.training_scope!r} does not match allowed_scope {allowed_scope!r}"
        )
    if allowed_scope == "LOCAL_RESEARCH_ONLY":
        _assert_manifest_authorizes_local_research(bundle.manifest)
        if bundle.competition_submission_scope_status != "NOT_SUBMISSION_CLEARED":
            raise PermissionError("local research bundle lost its NOT_SUBMISSION_CLEARED scope tag")
    else:
        _assert_manifest_authorizes_training(bundle.manifest)
    if _manifest_fingerprint(bundle.manifest) != bundle._manifest_fingerprint:
        raise PermissionError("verified candidate manifest token was modified")
    if not isinstance(bundle.candidate, pd.DataFrame):
        raise PermissionError("verified candidate token has no candidate DataFrame")
    if _candidate_frame_fingerprint(bundle.candidate) != bundle._frame_fingerprint:
        raise PermissionError("verified candidate rows were modified after admission")
    if bundle.manifest.get("candidate_sha256") != bundle.candidate_sha256:
        raise PermissionError("verified candidate token hash no longer matches its manifest")
    _validate_candidate_admission_frame(bundle.candidate)


def require_admitted_candidate(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    candidate_path: str | Path = DEFAULT_CANDIDATE,
    *,
    allowed_scope: str = "COMPETITION_SUBMISSION",
) -> _VerifiedCandidateBundle:
    """Load an external candidate only after every admission check passes."""
    if allowed_scope not in {"COMPETITION_SUBMISSION", "LOCAL_RESEARCH_ONLY"}:
        raise ValueError(f"unsupported candidate training scope: {allowed_scope!r}")
    manifest_file = Path(manifest_path)
    candidate_file = Path(candidate_path)
    manifest = json.loads(
        manifest_file.read_text(encoding="utf-8"),
        object_pairs_hook=_strict_json_object_pairs_hook,
    )
    if allowed_scope == "LOCAL_RESEARCH_ONLY":
        _assert_manifest_authorizes_local_research(manifest)
    else:
        _assert_manifest_authorizes_training(manifest)
    expected_sha = manifest.get("candidate_sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise RuntimeError("admitted manifest has no valid candidate_sha256")
    candidate_bytes = candidate_file.read_bytes()
    actual_sha = hashlib.sha256(candidate_bytes).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError("candidate Parquet SHA-256 does not match the admitted manifest")

    candidate = pd.read_parquet(io.BytesIO(candidate_bytes), engine="pyarrow").reset_index(drop=True)
    _validate_candidate_admission_frame(candidate)
    if allowed_scope == "LOCAL_RESEARCH_ONLY":
        group_count = int(candidate["prompt_group"].nunique())
        if len(candidate) != 2466 or group_count != 137:
            raise RuntimeError(
                "local research candidate must contain exactly 2,466 rows across 137 complete prompt groups"
            )
    frozen_candidate = candidate.copy(deep=True)
    frozen_manifest = copy.deepcopy(manifest)
    bundle = object.__new__(_VerifiedCandidateBundle)
    object.__setattr__(bundle, "candidate", frozen_candidate)
    object.__setattr__(bundle, "manifest", frozen_manifest)
    object.__setattr__(bundle, "candidate_sha256", actual_sha)
    object.__setattr__(bundle, "verified", True)
    object.__setattr__(bundle, "training_scope", allowed_scope)
    object.__setattr__(
        bundle,
        "competition_submission_scope_status",
        str(manifest.get("competition_submission_scope_status", "CLEARED")),
    )
    object.__setattr__(bundle, "_frame_fingerprint", _candidate_frame_fingerprint(frozen_candidate))
    object.__setattr__(bundle, "_manifest_fingerprint", _manifest_fingerprint(frozen_manifest))
    object.__setattr__(bundle, "_seal", _BUNDLE_SEAL)
    return bundle


def _load_authenticated_dev_with_folds(access_log_path: Path) -> pd.DataFrame:
    """Read authenticated official Dev only; keep its access log inside Track A output."""
    dev = load_dev_only(
        TRAIN_PATH,
        SPLIT_PATH,
        split_manifest_path=SPLIT_MANIFEST_PATH,
        access_log_path=access_log_path,
    )
    assignments, _ = authenticate_split(
        TRAIN_PATH,
        SPLIT_PATH,
        split_manifest_path=SPLIT_MANIFEST_PATH,
    )
    lockbox_ids = set(
        assignments.loc[assignments["partition"] == "prospective_lockbox", "id"].astype(str)
    )
    dev_assignments = assignments.loc[
        assignments["partition"] == "dev", ["id", "prompt_id", "dev_fold"]
    ].copy()
    dev["id"] = dev["id"].astype(str)
    dev["prompt_id"] = dev["prompt_id"].astype(str)
    dev_assignments["id"] = dev_assignments["id"].astype(str)
    dev_assignments["prompt_id"] = dev_assignments["prompt_id"].astype(str)
    dev_assignments["dev_fold"] = pd.to_numeric(dev_assignments["dev_fold"], errors="raise").astype("int64")
    if set(dev["id"]).intersection(lockbox_ids):
        raise AssertionError("authenticated Dev loader returned a Lockbox ID")
    result = dev.merge(
        dev_assignments,
        on="id",
        how="left",
        validate="one_to_one",
        suffixes=("", "_split"),
    )
    if result["dev_fold"].isna().any() or not result["prompt_id"].equals(result["prompt_id_split"]):
        raise AssertionError("authenticated Dev rows do not match their frozen prompt/fold assignments")
    result = result[["id", "prompt_id", "dev_fold", "text", "model"]].reset_index(drop=True)
    validate_dev_frame(result, enforce_r04_contract=True)
    return result


def validate_dev_frame(dev: pd.DataFrame, *, enforce_r04_contract: bool) -> None:
    required = {"id", "prompt_id", "dev_fold", "text", "model"}
    missing = sorted(required.difference(dev.columns))
    if missing:
        raise ValueError(f"Dev frame is missing columns: {missing}")
    if dev.empty or dev["id"].astype(str).duplicated().any():
        raise ValueError("Dev rows must be nonempty with unique IDs")
    if dev[["id", "prompt_id", "dev_fold", "model", "text"]].isna().any().any():
        raise ValueError("Dev frame contains null values in required fields")
    if not set(dev["model"].astype(str)).issubset(CANONICAL_LABELS):
        raise ValueError("Dev frame contains unknown canonical labels")
    folds = pd.to_numeric(dev["dev_fold"], errors="raise").astype(int)
    if set(folds.unique()) != set(range(5)):
        raise ValueError("Dev frame must contain all five frozen outer folds")
    prompt_fold_counts = pd.DataFrame({"prompt_id": dev["prompt_id"].astype(str), "fold": folds}).groupby("prompt_id")["fold"].nunique()
    if (prompt_fold_counts != 1).any():
        raise ValueError("an official prompt crosses outer Dev folds")
    if enforce_r04_contract:
        if len(dev) != 2159 or dev["prompt_id"].nunique() != 120:
            raise ValueError("official Dev must contain exactly 2,159 rows and 120 prompt groups")
        counts = pd.Series(folds).value_counts().reindex(range(5), fill_value=0).astype(int).tolist()
        if counts != [432, 432, 432, 432, 431]:
            raise ValueError(f"official Dev fold counts do not match R04: {counts}")
        per_class = dev["model"].astype(str).value_counts()
        expected = {119, 120}
        if not set(per_class.tolist()).issubset(expected) or set(per_class.index) != set(CANONICAL_LABELS):
            raise ValueError("official Dev class counts differ from the frozen R04 contract")


def compute_effective_weights(
    labels: Sequence[str],
    domain_weights: Sequence[float],
) -> tuple[np.ndarray, dict[str, float], dict[str, Any]]:
    """Combine domain sample weights with explicit class balancing.

    A single class multiplier is applied to every row of that label, so the
    official/external per-row ratio remains exactly 1.0:0.5.  The multiplier
    is computed from the sum of domain weights for that class; this makes the
    total effective weight equal across all 18 labels.  Passing these effective
    weights as ``sample_weight`` with ``class_weight=None`` is equivalent to
    multiplying both factors once; setting sklearn's ``class_weight='balanced'``
    as well would apply a second class multiplier and is deliberately avoided.
    """
    y = np.asarray(labels, dtype=object)
    domain = np.asarray(domain_weights, dtype=np.float64)
    if y.ndim != 1 or domain.ndim != 1 or len(y) != len(domain) or not len(y):
        raise ValueError("labels and domain_weights must be nonempty equal-length vectors")
    if not np.isfinite(domain).all() or (domain <= 0).any():
        raise ValueError("domain weights must be positive finite values")
    unknown = set(map(str, y)).difference(CANONICAL_LABELS)
    missing = set(CANONICAL_LABELS).difference(map(str, y))
    if unknown or missing:
        raise ValueError(f"weight input must cover canonical labels only (unknown={sorted(unknown)}, missing={sorted(missing)})")
    total_domain_weight = float(domain.sum())
    target_class_total = total_domain_weight / len(CANONICAL_LABELS)
    class_balance: dict[str, float] = {}
    effective = np.empty(len(y), dtype=np.float64)
    for label in CANONICAL_LABELS:
        mask = y.astype(str) == label
        class_domain_total = float(domain[mask].sum())
        if class_domain_total <= 0:
            raise ValueError(f"class {label} has no positive domain weight")
        class_balance[label] = target_class_total / class_domain_total
        effective[mask] = domain[mask] * class_balance[label]
    class_totals = {label: float(effective[y.astype(str) == label].sum()) for label in CANONICAL_LABELS}
    if not np.allclose(list(class_totals.values()), target_class_total, rtol=0.0, atol=1e-12):
        raise AssertionError("explicit class balancing did not normalize total weight per class")
    summary = {
        "effective_total_weight_by_class": class_totals,
        "class_balance_weight_by_label": class_balance,
        "total_effective_weight": float(effective.sum()),
        "target_total_per_class": target_class_total,
    }
    return effective, class_balance, summary


def _align_probabilities(model: LogisticRegression, matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(model.predict_proba(matrix), dtype=np.float64)
    ordered = np.zeros((raw.shape[0], len(CANONICAL_LABELS)), dtype=np.float64)
    for column, label in enumerate(model.classes_):
        ordered[:, CANONICAL_LABELS.index(str(label))] = raw[:, column]
    return ordered.argmax(axis=1), ordered


def _float64_log_loss(labels: Sequence[str], probabilities: np.ndarray) -> float:
    """Match metrics.evaluate_predictions/sklearn float64-eps clipping."""
    y = np.asarray(labels, dtype=object)
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape != (len(y), len(CANONICAL_LABELS)):
        raise ValueError("probability matrix does not match canonical labels")
    eps = np.finfo(np.float64).eps
    clipped = np.clip(probs, eps, 1.0 - eps)
    clipped = clipped / clipped.sum(axis=1, keepdims=True)
    label_index = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    indices = np.asarray([label_index[str(label)] for label in y], dtype=np.int64)
    return float(-np.log(clipped[np.arange(len(y)), indices]).mean())


def _bootstrap_with_log_loss(
    truth: pd.DataFrame,
    d0_probabilities: np.ndarray,
    d1_probabilities: np.ndarray,
    *,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Paired cluster bootstrap for BA and log loss on the same prompt draws."""
    if n_resamples <= 0:
        raise ValueError("bootstrap n_resamples must be positive")
    prompt_values = truth["prompt_id"].astype(str).tolist()
    labels = truth["model"].astype(str).tolist()
    unique_prompts = list(dict.fromkeys(prompt_values))
    rows_by_prompt: dict[str, list[int]] = {}
    for index, prompt in enumerate(prompt_values):
        rows_by_prompt.setdefault(prompt, []).append(index)
    label_indexes = {label: index for index, label in enumerate(CANONICAL_LABELS)}
    rng = np.random.default_rng(seed)
    d0_ba: list[float] = []
    d1_ba: list[float] = []
    d0_ll: list[float] = []
    d1_ll: list[float] = []
    for _ in range(n_resamples):
        draw = rng.integers(0, len(unique_prompts), size=len(unique_prompts))
        sampled_prompts = [unique_prompts[int(index)] for index in draw]
        sampled_rows = [row for prompt in sampled_prompts for row in rows_by_prompt[prompt]]
        sampled_labels = [labels[index] for index in sampled_rows]
        if set(sampled_labels) != set(CANONICAL_LABELS):
            continue
        d0 = d0_probabilities[np.asarray(sampled_rows, dtype=np.int64)]
        d1 = d1_probabilities[np.asarray(sampled_rows, dtype=np.int64)]
        d0_pred = d0.argmax(axis=1)
        d1_pred = d1.argmax(axis=1)
        d0_pred_labels = [CANONICAL_LABELS[index] for index in d0_pred]
        d1_pred_labels = [CANONICAL_LABELS[index] for index in d1_pred]
        d0_recalls = []
        d1_recalls = []
        for label in CANONICAL_LABELS:
            selected_positions = [index for index, value in enumerate(sampled_labels) if value == label]
            d0_recalls.append(
                sum(d0_pred_labels[index] == label for index in selected_positions) / len(selected_positions)
            )
            d1_recalls.append(
                sum(d1_pred_labels[index] == label for index in selected_positions) / len(selected_positions)
            )
        d0_ba.append(float(np.mean(d0_recalls)))
        d1_ba.append(float(np.mean(d1_recalls)))
        d0_ll.append(_float64_log_loss(sampled_labels, d0))
        d1_ll.append(_float64_log_loss(sampled_labels, d1))

    def interval(values: Sequence[float]) -> dict[str, float | None]:
        if not values:
            return {"mean": None, "ci95_low": None, "ci95_high": None}
        low, high = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
        return {"mean": float(np.mean(values)), "ci95_low": float(low), "ci95_high": float(high)}

    ba_delta = [right - left for left, right in zip(d0_ba, d1_ba)]
    ll_delta = [right - left for left, right in zip(d0_ll, d1_ll)]
    if len(d0_ba) != len(d0_ll):
        raise AssertionError("BA and log-loss bootstrap did not use the same scoreable prompt draws")
    return {
        "method": "paired prompt-cluster bootstrap; scoreable draws require all 18 labels, matching metrics.paired_prompt_cluster_bootstrap",
        "n_prompt_clusters": int(len(unique_prompts)),
        "n_resamples": int(n_resamples),
        "n_scoreable_draws": int(len(d0_ba)),
        "n_unscoreable_missing_class_draws": int(n_resamples - len(d0_ba)),
        "seed": int(seed),
        "log_loss_clip_epsilon": float(np.finfo(np.float64).eps),
        "log_loss_clipping_rule": "clip each float64 probability to [eps, 1-eps], renormalize each row, then mean negative log probability of the true class; eps=np.finfo(np.float64).eps, matching metrics.py's float64 sklearn log_loss behavior.",
        "balanced_accuracy": {
            "D0": interval(d0_ba),
            "D1": interval(d1_ba),
            "D1_minus_D0": interval(ba_delta),
        },
        "log_loss": {
            "D0": interval(d0_ll),
            "D1": interval(d1_ll),
            "D1_minus_D0": interval(ll_delta),
        },
    }


def _make_pipeline() -> FoldSparseFeaturePipeline:
    config, _ = protocol_config()
    return _pipeline_for(EXPERIMENT_ID, config["m2_sparse_experiments"])


def fit_paired_cv(
    dev: pd.DataFrame,
    candidate: _VerifiedCandidateBundle | tuple[str | Path, str | Path] | str | Path | pd.DataFrame | None = None,
    candidate_path: str | Path | None = None,
    *,
    manifest_path: str | Path | None = None,
    pipeline_factory: Callable[[], Any] | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = GLOBAL_SEED,
    enforce_r04_contract: bool = False,
    allowed_scope: str = "COMPETITION_SUBMISSION",
) -> dict[str, Any]:
    """Fit D0/D1 only with an admission token or paths resolved through the gate.

    A raw DataFrame is deliberately refused before Dev validation, feature
    fitting, or estimator fitting. Paths are accepted only as a manifest and
    candidate pair and are resolved by ``require_admitted_candidate`` here.
    """
    if isinstance(candidate, _VerifiedCandidateBundle):
        if candidate_path is not None or manifest_path is not None:
            raise PermissionError("do not mix a verified bundle with candidate path arguments")
        bundle = candidate
        _assert_verified_bundle(bundle, allowed_scope=allowed_scope)
    elif isinstance(candidate, tuple) and len(candidate) == 2 and candidate_path is None and manifest_path is None:
        bundle = require_admitted_candidate(candidate[0], candidate[1], allowed_scope=allowed_scope)
        _assert_verified_bundle(bundle, allowed_scope=allowed_scope)
    elif isinstance(candidate, (str, Path)) and candidate_path is not None and manifest_path is None:
        bundle = require_admitted_candidate(candidate, candidate_path, allowed_scope=allowed_scope)
        _assert_verified_bundle(bundle, allowed_scope=allowed_scope)
    elif candidate is None and manifest_path is not None and candidate_path is not None:
        bundle = require_admitted_candidate(manifest_path, candidate_path, allowed_scope=allowed_scope)
        _assert_verified_bundle(bundle, allowed_scope=allowed_scope)
    else:
        raise PermissionError("D1 requires a gate-issued verified bundle or an admission manifest/candidate path pair")
    validate_dev_frame(dev, enforce_r04_contract=enforce_r04_contract)
    candidate_frame = bundle.candidate
    pipeline_factory = pipeline_factory or _make_pipeline
    dev = dev.reset_index(drop=True).copy()
    candidate_frame = candidate_frame.reset_index(drop=True).copy()
    labels = dev["model"].astype(str).to_numpy()
    ids = dev["id"].astype(str).to_numpy()
    texts = dev["text"].astype(str).tolist()
    ext_labels = candidate_frame["model"].astype(str).to_numpy()
    ext_texts = candidate_frame["text"].astype(str).tolist()
    d0_probs = np.zeros((len(dev), len(CANONICAL_LABELS)), dtype=np.float64)
    d1_probs = np.zeros_like(d0_probs)
    d0_records: dict[str, Any] = {}
    d1_records: dict[str, Any] = {}
    config, _ = protocol_config()
    classifier_cfg = config["m2_sparse_experiments"][EXPERIMENT_ID]
    c_value = float(classifier_cfg["C"])
    max_iter = int(classifier_cfg["max_iter"])
    model_seed = int(classifier_cfg.get("seed", config["global_seed"]))

    for fold in range(5):
        train_mask = dev["dev_fold"].astype(int).to_numpy() != fold
        val_mask = ~train_mask
        train_indices = np.flatnonzero(train_mask)
        val_indices = np.flatnonzero(val_mask)
        official_train_texts = [texts[index] for index in train_indices]
        val_texts = [texts[index] for index in val_indices]

        # D0 uses only official outer-train text for all learned feature state.
        d0_pipeline = pipeline_factory()
        x0_train = d0_pipeline.fit_transform(official_train_texts)
        x0_val = d0_pipeline.transform(val_texts)
        w0, class_balance0, weight_summary0 = compute_effective_weights(
            labels[train_indices], np.full(len(train_indices), OFFICIAL_DOMAIN_WEIGHT, dtype=np.float64)
        )
        d0_model = LogisticRegression(
            C=c_value,
            max_iter=max_iter,
            solver="lbfgs",
            class_weight=None,
            random_state=model_seed,
        )
        d0_model.fit(x0_train, labels[train_indices], sample_weight=w0)
        _, fold_d0_probs = _align_probabilities(d0_model, x0_val)
        d0_probs[val_indices] = fold_d0_probs
        d0_records[str(fold)] = {
            "fit_scope": "official_outer_train_fold_only",
            "official_train_rows": int(len(train_indices)),
            "external_train_rows": 0,
            "validation_rows": int(len(val_indices)),
            "feature_fit_rows": int(len(official_train_texts)),
            "class_balance_weight_by_label": class_balance0,
            "effective_weight_summary": weight_summary0,
        }

        # D1 refits a fresh fold-local feature pipeline on official train plus
        # admitted external text; outer validation remains the same official-only set.
        d1_train_texts = official_train_texts + ext_texts
        d1_labels = np.concatenate([labels[train_indices], ext_labels])
        d1_domains = np.concatenate(
            [
                np.full(len(train_indices), OFFICIAL_DOMAIN_WEIGHT, dtype=np.float64),
                np.full(len(candidate_frame), EXTERNAL_DOMAIN_WEIGHT, dtype=np.float64),
            ]
        )
        d1_pipeline = pipeline_factory()
        x1_train = d1_pipeline.fit_transform(d1_train_texts)
        x1_val = d1_pipeline.transform(val_texts)
        w1, class_balance1, weight_summary1 = compute_effective_weights(d1_labels, d1_domains)
        d1_model = LogisticRegression(
            C=c_value,
            max_iter=max_iter,
            solver="lbfgs",
            class_weight=None,
            random_state=model_seed,
        )
        d1_model.fit(x1_train, d1_labels, sample_weight=w1)
        _, fold_d1_probs = _align_probabilities(d1_model, x1_val)
        d1_probs[val_indices] = fold_d1_probs
        per_class_domain = {}
        for label in CANONICAL_LABELS:
            official_mask = (d1_labels == label) & (d1_domains == OFFICIAL_DOMAIN_WEIGHT)
            external_mask = (d1_labels == label) & (d1_domains == EXTERNAL_DOMAIN_WEIGHT)
            official_row_weight = float(w1[official_mask][0]) if official_mask.any() else 0.0
            external_row_weight = float(w1[external_mask][0]) if external_mask.any() else 0.0
            per_class_domain[label] = {
                "official_rows": int(official_mask.sum()),
                "external_rows": int(external_mask.sum()),
                "official_domain_weight_per_row": OFFICIAL_DOMAIN_WEIGHT,
                "external_domain_weight_per_row": EXTERNAL_DOMAIN_WEIGHT,
                "official_effective_weight_per_row": official_row_weight,
                "external_effective_weight_per_row": external_row_weight,
                "official_to_external_effective_row_weight_ratio": float(official_row_weight / external_row_weight)
                if external_row_weight else None,
                "official_effective_weight_total": float(w1[official_mask].sum()),
                "external_effective_weight_total": float(w1[external_mask].sum()),
            }
        d1_records[str(fold)] = {
            "fit_scope": "official_outer_train_fold_plus_admitted_candidate",
            "official_train_rows": int(len(train_indices)),
            "external_train_rows": int(len(candidate_frame)),
            "validation_rows": int(len(val_indices)),
            "feature_fit_rows": int(len(d1_train_texts)),
            "sample_weight_contract": {
                "official_domain_weight": OFFICIAL_DOMAIN_WEIGHT,
                "external_domain_weight": EXTERNAL_DOMAIN_WEIGHT,
                "class_weight_parameter": None,
                "class_balance_applied_exactly_once_in_sample_weight": True,
                "effective_weight_formula": "w_i = domain_weight_i * class_balance_weight(y_i)",
                "effective_weight_total_equal_for_all_classes": True,
                "official_external_base_ratio": "1.0:0.5",
                "official_external_effective_per_row_ratio_within_class": "2.0:1.0",
                "class_balance_weight_by_label": class_balance1,
                "effective_weight_summary": weight_summary1,
                "per_class_domain_weight_totals": per_class_domain,
            },
        }
        del x0_train, x0_val, x1_train, x1_val, d0_model, d1_model, d0_pipeline, d1_pipeline

    truth = dev[["id", "prompt_id", "model"]].copy().reset_index(drop=True)
    d0_predictions = np.asarray([CANONICAL_LABELS[index] for index in d0_probs.argmax(axis=1)], dtype=object)
    d1_predictions = np.asarray([CANONICAL_LABELS[index] for index in d1_probs.argmax(axis=1)], dtype=object)
    d0_prediction_frame = pd.DataFrame({"id": ids, "model": d0_predictions})
    d1_prediction_frame = pd.DataFrame({"id": ids, "model": d1_predictions})
    bootstrap = _bootstrap_with_log_loss(
        truth,
        d0_probs,
        d1_probs,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    paired_ba = paired_prompt_cluster_bootstrap(
        truth,
        d0_prediction_frame,
        d1_prediction_frame,
        n_resamples=bootstrap_resamples,
        seed=seed,
    )
    if paired_ba["n_scoreable_draws"] != bootstrap["n_scoreable_draws"]:
        raise AssertionError("BA bootstrap does not match the metrics.py paired bootstrap draw count")
    if paired_ba["delta_b_minus_a"] != bootstrap["balanced_accuracy"]["D1_minus_D0"]:
        raise AssertionError("local paired BA bootstrap differs from metrics.py paired_prompt_cluster_bootstrap")

    return {
        "experiment_id": EXPERIMENT_ID,
        "validation_scope": "100% official Dev outer validation fold; no external validation rows",
        "d0": {"folds": d0_records, "oof_probabilities": d0_probs, "oof_predictions": d0_predictions},
        "d1": {"folds": d1_records, "oof_probabilities": d1_probs, "oof_predictions": d1_predictions},
        "bootstrap": bootstrap,
        "paired_balanced_accuracy_crosscheck_metrics_py": paired_ba,
    }


def run_d0_d1(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    candidate_path: str | Path = DEFAULT_CANDIDATE,
    *,
    dev_df: pd.DataFrame | None = None,
    pipeline_factory: Callable[[], Any] | None = None,
    bootstrap_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = GLOBAL_SEED,
    enforce_r04_contract: bool = True,
    allowed_scope: str = "COMPETITION_SUBMISSION",
) -> dict[str, Any]:
    """Admission-gated D0/D1 runner; gate always precedes Dev loading and fitting."""
    admitted_candidate = require_admitted_candidate(
        manifest_path, candidate_path, allowed_scope=allowed_scope
    )
    if dev_df is None:
        access_log_path = OUTPUT_DIR / "dev_only_access_log.jsonl"
        dev_df = _load_authenticated_dev_with_folds(access_log_path)
    return fit_paired_cv(
        dev_df,
        admitted_candidate,
        pipeline_factory=pipeline_factory,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        enforce_r04_contract=enforce_r04_contract,
        allowed_scope=allowed_scope,
    )


def _pending_report(manifest: Mapping[str, Any]) -> dict[str, Any]:
    status = manifest.get("admission_status")
    if status == "ADMISSION_PENDING":
        return {
            "status": "ADMISSION_PENDING",
            "message": "ADMISSION_PENDING — D1 not executed",
            "d0_executed": False,
            "d1_executed": False,
            "external_rows_fit": 0,
            "model_fit_started": False,
        }
    return {"status": status}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--candidate", type=Path, default=DEFAULT_CANDIDATE)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(
            args.manifest.read_text(encoding="utf-8"),
            object_pairs_hook=_strict_json_object_pairs_hook,
        )
        if manifest.get("admission_status") == "ADMISSION_PENDING":
            print(json.dumps(_pending_report(manifest), ensure_ascii=False, sort_keys=True))
            return 0
        if args.check_only:
            candidate = require_admitted_candidate(args.manifest, args.candidate)
            print(
                json.dumps(
                    {
                        "status": "ADMITTED_CHECK_ONLY",
                        "candidate_rows_checked": int(len(candidate.candidate)),
                        "d1_executed": False,
                        "model_fit_started": False,
                    },
                    sort_keys=True,
                )
            )
            return 0
        if sorted(set(args.folds)) != list(range(5)):
            raise ValueError("this paired B03 trainer requires all frozen outer folds 0..4")
        result = run_d0_d1(args.manifest, args.candidate, enforce_r04_contract=True)
        serializable = {
            "status": "COMPLETED",
            "experiment_id": result["experiment_id"],
            "outer_folds": sorted(result["d0"]["folds"]),
            "d0_fold_rows": {key: {k: value for k, value in record.items() if k != "class_balance_weight_by_label" and k != "effective_weight_summary"} for key, record in result["d0"]["folds"].items()},
            "d1_fold_rows": {key: {k: value for k, value in record.items() if k != "sample_weight_contract"} | {"sample_weight_contract": {k: v for k, v in record["sample_weight_contract"].items() if k not in {"class_balance_weight_by_label", "effective_weight_summary", "per_class_domain_weight_totals"}}} for key, record in result["d1"]["folds"].items()},
            "bootstrap": result["bootstrap"],
            "paired_balanced_accuracy_crosscheck_metrics_py": result["paired_balanced_accuracy_crosscheck_metrics_py"],
        }
        print(json.dumps(serializable, ensure_ascii=False, sort_keys=True))
        return 0
    except (PermissionError, RuntimeError, ValueError, OSError) as exc:
        print(
            json.dumps(
                {
                    "status": "REFUSED_OR_FAILED_CLOSED",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "d1_executed": False,
                    "model_fit_started": False,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )
        return 2


if __name__ == "__main__":  # pragma: no cover - exercised via CLI verification
    raise SystemExit(main())
