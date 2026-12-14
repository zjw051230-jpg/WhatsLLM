"""Lockbox-safe loaders and the one-way official overlap gate."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from .csv_utils import iter_strict_csv_rows, read_csv_filtered_by_id, read_strict_csv
from .schema import (
    CANONICAL_LABELS,
    DataContractError,
    LockboxAccessError,
    validate_official_train_df,
)
from .split import (
    ALGORITHM_VERSION,
    SPLIT_SEED,
    _canonical_assignments,
    _canonical_json_hash,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ACCESS_LOG = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts/lockbox_access_log.jsonl"
SPLIT_COLUMNS = ("id", "prompt_id", "partition", "dev_fold")
UNLOCK_TOKEN = "R06_PREREGISTERED_SINGLE_OPENING"
DEFAULT_STATE_DIR = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts"
OFFICIAL_OVERLAP_COSINE_THRESHOLD = 0.30
OFFICIAL_OVERLAP_MAX_FEATURES = 25000
TRUSTED_OFFICIAL_TRAIN_SHA256 = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
TRUSTED_CANONICAL_SPLIT_SHA256 = "03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35"
TRUSTED_MANIFEST_CANONICAL_SHA256 = "35671200f6cbd71a466343a9312a8aef30b1506cc1db43404729f79a6e98c2d8"
FORBIDDEN_PATH_TOKENS = ("ntl666", "prefit", "pb115", "full_train", "full-train", "fulltrain")
FORBIDDEN_PATH_ROOTS = (
    ("reproduction", "data", "pb115"),
    ("reproduction", "data", "n02-fast-smoke", "prefit"),
    ("reproduction", "data", "dahal", "lora"),
    ("dahal", "lora"),
    ("reproduction", "runs", "ntl-r01"),
)


def reject_legacy_cache_path(path: str | Path) -> None:
    """Reject paths associated with known full-train or prefit cache artifacts."""
    resolved = Path(path).expanduser().resolve(strict=False)
    parts = tuple(part.casefold() for part in resolved.parts)
    rendered = "/".join(parts)
    for token in FORBIDDEN_PATH_TOKENS:
        if token in rendered:
            raise LockboxAccessError("legacy or prefit cache path is forbidden")
    for root in FORBIDDEN_PATH_ROOTS:
        width = len(root)
        if any(parts[index : index + width] == root for index in range(len(parts) - width + 1)):
            raise LockboxAccessError("legacy or prefit cache path is forbidden")


def _read_split(split_csv: str | Path) -> pd.DataFrame:
    frame = read_strict_csv(split_csv, SPLIT_COLUMNS)
    if frame["prompt_id"].map(lambda value: not value or not value.strip()).any():
        raise DataContractError("split contains empty prompt IDs")
    if frame["partition"].map(lambda value: not value or value != value.strip()).any():
        raise DataContractError("split contains invalid partition values")
    folds: list[int] = []
    for value in frame["dev_fold"]:
        if not re.fullmatch(r"-?(?:0|[1-9][0-9]*)", value):
            raise DataContractError("split dev_fold values must be canonical integers")
        folds.append(int(value))
    frame["dev_fold"] = np.asarray(folds, dtype=np.int64)
    if not set(frame["partition"].unique()).issubset({"dev", "prospective_lockbox"}):
        raise DataContractError("split contains an unknown partition")
    dev = frame["partition"] == "dev"
    lockbox = frame["partition"] == "prospective_lockbox"
    if not frame.loc[dev, "dev_fold"].isin(range(5)).all():
        raise DataContractError("Dev rows must have dev_fold values from 0 through 4")
    if not (frame.loc[lockbox, "dev_fold"] == -1).all():
        raise DataContractError("prospective lockbox rows must have dev_fold=-1")
    if frame["id"].tolist() != sorted(frame["id"].tolist()):
        raise DataContractError("split assignments must be sorted by ID")
    return frame


def authenticate_split(
    train_csv: str | Path,
    split_csv: str | Path,
    split_manifest_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Authenticate file hashes, canonical rows, and the deterministic prompt route."""

    reject_legacy_cache_path(train_csv)
    manifest_path = (
        Path(split_manifest_path)
        if split_manifest_path is not None
        else Path(split_csv).with_name("split_manifest.json")
    )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        split = _read_split(split_csv)
        official_hash = sha256_file(train_csv)
    except Exception as exc:
        raise LockboxAccessError(f"split authentication failed: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict):
        raise LockboxAccessError("split manifest must be a JSON object")
    if manifest.get("algorithm_version") != ALGORITHM_VERSION or manifest.get("seed") != SPLIT_SEED:
        raise LockboxAccessError("split manifest algorithm or seed is not canonical")
    if manifest.get("input_sha256") != official_hash:
        raise LockboxAccessError("official train SHA-256 does not match frozen manifest")
    if TRUSTED_OFFICIAL_TRAIN_SHA256 is not None and official_hash != TRUSTED_OFFICIAL_TRAIN_SHA256:
        raise LockboxAccessError("official train SHA-256 does not match trusted repository digest")
    canonical_records = _canonical_assignments(split)
    split_hash = _canonical_json_hash(canonical_records)
    if manifest.get("canonical_split_sha256") != split_hash:
        raise LockboxAccessError("split assignment SHA-256 does not match frozen manifest")
    if TRUSTED_CANONICAL_SPLIT_SHA256 is not None and split_hash != TRUSTED_CANONICAL_SPLIT_SHA256:
        raise LockboxAccessError("split assignment SHA-256 does not match trusted frozen digest")
    canonical_manifest = dict(manifest)
    stored_manifest_hash = canonical_manifest.pop("manifest_canonical_sha256", None)
    if not isinstance(stored_manifest_hash, str) or _canonical_json_hash(canonical_manifest) != stored_manifest_hash:
        raise LockboxAccessError("split manifest canonical SHA-256 is invalid")
    if TRUSTED_MANIFEST_CANONICAL_SHA256 is not None and stored_manifest_hash != TRUSTED_MANIFEST_CANONICAL_SHA256:
        raise LockboxAccessError("split manifest canonical SHA-256 does not match trusted frozen digest")

    prompt_ids = sorted(set(split["prompt_id"].tolist()))
    if len(prompt_ids) != 150 or len(split) != 2699:
        raise LockboxAccessError("authenticated split has an invalid row or prompt count")
    prompt_order = sorted(
        prompt_ids,
        key=lambda prompt_id: (
            hashlib.sha256(f"{SPLIT_SEED}::{prompt_id}".encode("utf-8")).hexdigest(),
            prompt_id,
        ),
    )
    expected_routes: dict[str, tuple[str, int]] = {}
    for prompt_id in prompt_order[:30]:
        expected_routes[prompt_id] = ("prospective_lockbox", -1)
    for index, prompt_id in enumerate(prompt_order[30:]):
        expected_routes[prompt_id] = ("dev", index % 5)
    observed_routes = split.groupby("prompt_id", sort=False).agg(
        partitions=("partition", "nunique"), folds=("dev_fold", "nunique")
    )
    if (observed_routes["partitions"] != 1).any() or (observed_routes["folds"] != 1).any():
        raise LockboxAccessError("split contains prompt crossings")
    for row in split.itertuples(index=False):
        if (row.partition, int(row.dev_fold)) != expected_routes[row.prompt_id]:
            raise LockboxAccessError("split route differs from the deterministic prompt hash")
    fold_prompts = split.loc[split["partition"] == "dev"].groupby("dev_fold")["prompt_id"].nunique()
    if len(fold_prompts) != 5 or not (fold_prompts == 24).all():
        raise LockboxAccessError("split does not contain five Dev folds of 24 prompts")
    if manifest.get("total_rows") != 2699 or manifest.get("total_prompts") != 150:
        raise LockboxAccessError("split manifest structural counts are invalid")
    dev_rows = int((split["partition"] == "dev").sum())
    lockbox_rows = int((split["partition"] == "prospective_lockbox").sum())
    if (
        manifest.get("dev_rows") != dev_rows
        or manifest.get("lockbox_rows") != lockbox_rows
        or dev_rows + lockbox_rows != 2699
    ):
        raise LockboxAccessError("split manifest row counts are invalid")
    if manifest.get("dev_prompts") != 120 or manifest.get("lockbox_prompts") != 30:
        raise LockboxAccessError("split manifest partition counts are invalid")
    if manifest.get("dev_fold_prompt_counts") != {str(i): 24 for i in range(5)}:
        raise LockboxAccessError("split manifest fold counts are invalid")
    expected_fold_rows = {
        str(fold): int((split["dev_fold"] == fold).sum()) for fold in range(5)
    }
    if manifest.get("dev_fold_row_counts") != expected_fold_rows:
        raise LockboxAccessError("split manifest fold row counts are invalid")
    if manifest.get("canonical_labels") != list(CANONICAL_LABELS):
        raise LockboxAccessError("split manifest canonical label order is invalid")
    if manifest.get("lockbox_all_18_classes_covered") is not True:
        raise LockboxAccessError("split manifest class-coverage assertion is invalid")
    return split, manifest


def _log_event(
    access_log_path: str | Path,
    *,
    event: str,
    allowed: bool,
    lockbox_opened: bool,
    phase: str,
    rows_returned: int = 0,
    reason: str | None = None,
) -> None:
    path = Path(access_log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    entry: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "event": event,
        "phase": phase,
        "allowed": bool(allowed),
        "lockbox_opened": bool(lockbox_opened),
        "rows_returned": int(rows_returned),
    }
    if reason:
        entry["reason"] = reason[:240]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n")


def load_dev_only(
    train_csv: str | Path,
    split_csv: str | Path,
    *,
    split_manifest_path: str | Path | None = None,
    access_log_path: str | Path = DEFAULT_ACCESS_LOG,
) -> pd.DataFrame:
    """Authenticate the frozen route, then stream and retain Dev rows only."""

    try:
        split, manifest = authenticate_split(train_csv, split_csv, split_manifest_path)
        dev = _stream_partition_rows(train_csv, split, "dev")
        if sha256_file(train_csv) != manifest["input_sha256"]:
            raise LockboxAccessError("official train changed while Dev rows were being streamed")
        if len(dev) != int(manifest.get("dev_rows", -1)):
            raise LockboxAccessError("Dev row count differs from authenticated manifest")
        validate_official_train_df(dev, strict_contract=False)
    except Exception as exc:
        _log_event(
            access_log_path,
            event="dev_only_read",
            allowed=False,
            lockbox_opened=False,
            phase="R03",
            reason=type(exc).__name__,
        )
        raise
    _log_event(
        access_log_path,
        event="dev_only_read",
        allowed=True,
        lockbox_opened=False,
        phase="R03",
        rows_returned=len(dev),
    )
    return dev.reset_index(drop=True)


def _stream_partition_rows(
    train_csv: str | Path,
    split: pd.DataFrame,
    partition: str,
) -> pd.DataFrame:
    """Read every row structurally but inspect labels/text only for the target partition."""

    route_by_id = {
        row.id: (row.prompt_id, row.partition)
        for row in split.itertuples(index=False)
    }
    total_rows = 0
    allowed_ids = {identifier for identifier, route in route_by_id.items() if route[1] == partition}

    def validate_record_id(identifier: str) -> None:
        nonlocal total_rows
        total_rows += 1
        if identifier not in route_by_id:
            raise LockboxAccessError("official CSV contains an ID outside the authenticated split")

    selected = read_csv_filtered_by_id(
        train_csv,
        allowed_ids,
        id_column="id",
        expected_columns=("id", "prompt_id", "text", "model"),
        on_record_id=validate_record_id,
    )
    if total_rows != len(route_by_id) or len(route_by_id) != total_rows:
        raise LockboxAccessError("official CSV row coverage differs from authenticated split")
    for row in selected.itertuples(index=False):
        route = route_by_id[str(row.id)]
        if str(row.prompt_id) != route[0] or route[1] != partition:
            raise LockboxAccessError("official prompt ID does not match its authenticated route")
    expected_prompt_count = int(
        split.loc[split["partition"] == partition, "prompt_id"].nunique()
    )
    if int(selected["prompt_id"].nunique()) != expected_prompt_count:
        raise LockboxAccessError("official CSV prompt coverage differs from authenticated split")
    return selected.reset_index(drop=True)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r} is forbidden")


def _validate_r06_preregistration(
    preregistration_path: str | Path | None,
    *,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    if preregistration_path is None:
        raise LockboxAccessError("R06 preregistration JSON is required")
    path = Path(preregistration_path)
    try:
        preregistration = json.loads(
            path.read_text(encoding="utf-8"),
            parse_constant=_reject_json_constant,
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise LockboxAccessError("R06 preregistration must be valid strict JSON") from exc
    required = (
        "candidate_id",
        "comparator_id",
        "gross_regression_rule",
        "expected_split_manifest_sha256",
        "authorized_stage",
    )
    if not isinstance(preregistration, dict):
        raise LockboxAccessError("R06 preregistration JSON must be an object")
    if any(not isinstance(preregistration.get(key), str) or not preregistration[key].strip() for key in required):
        raise LockboxAccessError("R06 preregistration is missing required non-empty fields")
    if preregistration["authorized_stage"] != "R06":
        raise LockboxAccessError("R06 preregistration has the wrong authorized_stage")
    if preregistration["expected_split_manifest_sha256"] != manifest.get("manifest_canonical_sha256"):
        raise LockboxAccessError("R06 preregistration targets a different split manifest")
    return preregistration


def _assert_no_prior_lockbox_opening(access_log_path: str | Path) -> None:
    path = Path(access_log_path)
    if not path.exists():
        return
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    raise ValueError("access log entry must be an object")
                if entry.get("lockbox_opened") is True:
                    raise LockboxAccessError("access log records a prior lockbox opening")
    except LockboxAccessError:
        raise
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise LockboxAccessError("lockbox access log is unreadable or malformed") from exc


def load_prospective_lockbox(
    train_csv: str | Path,
    split_csv: str | Path,
    *,
    unlock_token: str | None = None,
    preregistration_path: str | Path | None = None,
    phase: str = "R03",
) -> pd.DataFrame:
    """Deny through R03-R05 and enforce one atomic preregistered R06 opening."""

    state_dir = Path(DEFAULT_STATE_DIR)
    access_log_path = state_dir / "lockbox_access_log.jsonl"
    event = "prospective_lockbox_attempt"
    reason: str | None = None
    sentinel_created = False
    try:
        if phase != "R06":
            reason = "prospective lockbox remains closed before R06"
            raise LockboxAccessError(reason)
        if unlock_token != UNLOCK_TOKEN:
            reason = "R06 preregistered unlock token is missing or invalid"
            raise LockboxAccessError(reason)
        split, manifest = authenticate_split(train_csv, split_csv)
        preregistration = _validate_r06_preregistration(
            preregistration_path,
            manifest=manifest,
        )
        state_dir.mkdir(parents=True, exist_ok=True)
        _assert_no_prior_lockbox_opening(access_log_path)
        sentinel = state_dir / "lockbox_single_opening.lock"
        lock_payload = {
            "candidate_id": preregistration["candidate_id"],
            "comparator_id": preregistration["comparator_id"],
            "expected_split_manifest_sha256": manifest["manifest_canonical_sha256"],
            "authorized_stage": "R06",
        }
        try:
            descriptor = os.open(
                str(sentinel),
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except OSError as exc:
            if exc.errno == errno.EEXIST:
                reason = "the atomic single-opening sentinel already exists"
                raise LockboxAccessError(reason) from exc
            raise LockboxAccessError("unable to create atomic lockbox sentinel") from exc
        sentinel_created = True
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(lock_payload, sort_keys=True, separators=(",", ":")) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        return_frame = _stream_partition_rows(
            train_csv,
            split,
            "prospective_lockbox",
        )
        if sha256_file(train_csv) != manifest["input_sha256"]:
            raise LockboxAccessError("official train changed while lockbox rows were being streamed")
        if len(return_frame) != int(manifest.get("lockbox_rows", -1)):
            raise LockboxAccessError("lockbox row count differs from authenticated manifest")
        validate_official_train_df(return_frame, strict_contract=False)
    except Exception as exc:
        failure_reason = reason or type(exc).__name__
        _log_event(
            access_log_path,
            event=event,
            allowed=False,
            lockbox_opened=False,
            phase=phase,
            reason=failure_reason,
        )
        if isinstance(exc, LockboxAccessError):
            raise
        raise LockboxAccessError(failure_reason) from exc
    _log_event(
        access_log_path,
        event=event,
        allowed=True,
        lockbox_opened=sentinel_created,
        phase=phase,
        rows_returned=len(return_frame),
    )
    return return_frame


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _check_split_id_coverage(train_ids: set[str], split_csv: str | Path) -> None:
    split_ids = set(read_strict_csv(split_csv, SPLIT_COLUMNS)["id"].tolist())
    if train_ids != split_ids:
        raise DataContractError("overlap gate split IDs do not match official train IDs")


def _stream_all_official_texts_for_gate(
    train_csv: str | Path,
    split: pd.DataFrame,
) -> list[str]:
    routes = {
        row.id: row.prompt_id for row in split.itertuples(index=False)
    }
    texts: list[str] = []
    seen_ids: set[str] = set()
    for row in iter_strict_csv_rows(train_csv, ("id", "prompt_id", "text", "model")):
        identifier, prompt_id = row[0], row[1]
        if identifier not in routes or routes[identifier] != prompt_id:
            raise LockboxAccessError("official gate input IDs/prompts differ from authenticated split")
        if identifier in seen_ids:
            raise DataContractError("official gate input has duplicate IDs")
        seen_ids.add(identifier)
        texts.append(row[2])
    if seen_ids != set(routes) or len(texts) != 2699:
        raise LockboxAccessError("official gate input does not cover authenticated split")
    if any(not text.strip() for text in texts):
        raise DataContractError("official gate input contains empty text")
    return texts


def isolated_official_overlap_gate(
    candidate_texts: Sequence[str],
    candidate_group_ids: Sequence[Any],
    train_csv: str | Path,
    split_csv: str | Path,
) -> dict[str, Any]:
    """One-way exact/near-duplicate gate against all official training texts.

    Return values contain candidate-row booleans and aggregate counts only. No
    matched official identifier, partition, class, text, or similarity score is
    exposed by this function.
    """

    texts = list(candidate_texts)
    groups = list(candidate_group_ids)
    if len(texts) != len(groups):
        raise DataContractError("candidate_texts and candidate_group_ids must have equal length")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise DataContractError("candidate texts must be non-empty strings")
    for group in groups:
        if not isinstance(group, str) or not group or group.strip() != group:
            raise DataContractError("candidate group IDs must be canonical non-empty strings")

    split, manifest = authenticate_split(train_csv, split_csv)
    _check_split_id_coverage(set(split["id"].tolist()), split_csv)
    official_texts = _stream_all_official_texts_for_gate(train_csv, split)
    if sha256_file(train_csv) != manifest["input_sha256"]:
        raise LockboxAccessError("official train changed while overlap gate text was being streamed")
    official_raw = set(official_texts)
    official_normalized = {_normalize_text(text) for text in official_texts}
    exact_or_norm = np.fromiter(
        (
            text in official_raw or _normalize_text(text) in official_normalized
            for text in texts
        ),
        dtype=bool,
        count=len(texts),
    )

    near_dup = np.zeros(len(texts), dtype=bool)
    if texts:
        vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=OFFICIAL_OVERLAP_MAX_FEATURES,
            lowercase=True,
            strip_accents=None,
            token_pattern=r"(?u)\b\w\w+\b",
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=False,
            dtype=np.float64,
        )
        try:
            official_matrix = vectorizer.fit_transform(official_texts).tocsr()
        except ValueError as exc:
            if "empty vocabulary" not in str(exc).casefold():
                raise DataContractError("official TF-IDF fit failed") from exc
            official_matrix = None
        if official_matrix is not None:
            for start in range(0, len(texts), 512):
                stop = min(start + 512, len(texts))
                candidate_matrix = vectorizer.transform(texts[start:stop]).tocsr()
                similarities = candidate_matrix @ official_matrix.T
                maxima = np.asarray(similarities.max(axis=1).toarray()).reshape(-1)
                near_dup[start:stop] = maxima >= OFFICIAL_OVERLAP_COSINE_THRESHOLD

    quarantined = exact_or_norm | near_dup
    group_hits: dict[Any, bool] = {}
    for group, hit in zip(groups, quarantined):
        group_hits[group] = group_hits.get(group, False) or bool(hit)
    row_quarantined = np.fromiter(
        (group_hits[group] for group in groups), dtype=bool, count=len(groups)
    )
    return {
        "row_exact_or_norm_hit": exact_or_norm,
        "row_near_dup_hit": near_dup,
        "row_quarantined": row_quarantined,
        "n_rows": int(len(texts)),
        "n_exact_or_norm_hits": int(exact_or_norm.sum()),
        "n_near_dup_hits": int(near_dup.sum()),
        "n_rows_quarantined": int(row_quarantined.sum()),
        "n_groups_quarantined": int(sum(group_hits.values())),
    }
