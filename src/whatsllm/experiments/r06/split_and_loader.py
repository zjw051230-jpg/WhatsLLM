"""Immutable R06 split generation and streaming Dev-50-only projection."""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ...csv_utils import read_csv_filtered_by_id, read_strict_csv
from ...schema import CANONICAL_LABELS, DataContractError, OFFICIAL_COLUMNS


PROJECT_ROOT = Path(__file__).resolve().parents[4]
R03_SPLIT_PATH = PROJECT_ROOT / "research/NTL-R03/artifacts/split_assignments.csv"
R03_MANIFEST_PATH = PROJECT_ROOT / "research/NTL-R03/artifacts/split_manifest.json"
R03_EDA_PATH = PROJECT_ROOT / "research/NTL-R03/artifacts/dev_eda_summary.json"
TRAIN_PATH = PROJECT_ROOT / "reproduction/data/official/train.csv"
R06_ARTIFACT_DIR = PROJECT_ROOT / "research/NTL-R06/artifacts"
R06_SPLIT_PATH = R06_ARTIFACT_DIR / "r06_split_assignments.csv"
R06_MANIFEST_PATH = R06_ARTIFACT_DIR / "r06_split_manifest.json"
PROJECTION_PATH = PROJECT_ROOT / "data/curated/NTL-R06/r06_dev50_projection.parquet"
DEFAULT_ACCESS_LOG = PROJECT_ROOT / "reproduction/runs/NTL-R06/dev50_access_log.jsonl"

R03_COLUMNS = ("id", "prompt_id", "partition", "dev_fold")
R06_COLUMNS = ("id", "prompt_id", "partition", "r06_dev_fold", "r03_partition")
R03_CANONICAL_SHA256 = "03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35"
R03_SPLIT_FILE_SHA256 = "7257ae846d2b820be42028cd8ac0538860f5613e0bc1c65a705a338b4e550503"
R03_MANIFEST_FILE_SHA256 = "4ac8e52e360e0cb3cfac2588ab8647bd38f101a1035a39420d3e3b2a1a0d3eb2"
TRAIN_SHA256 = "40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707"
SPLIT_ALGORITHM = "NTL-R06-SHA256-DEV50-HOLDOUT100-V1"
SPLIT_SEED = "NTL-R06-SPLIT-v1|"
CV_SEED = "NTL-R06-CV-v1|"
HISTORICAL_EXPOSURE_NOTE = (
    "The 100-prompt prospective fixed holdout combines 30 legacy Lockbox prompts and "
    "70 prompts that were previously in R03 Dev. All 150 prompts were observed in "
    "R01/R02; this is a prospective fixed holdout with known historical exposure, "
    "not a historically blind test set."
)


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _r03_canonical_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    ordered = frame.sort_values("id", kind="mergesort")
    return [
        {
            "id": str(row.id),
            "prompt_id": str(row.prompt_id),
            "partition": str(row.partition),
            "dev_fold": int(row.dev_fold),
        }
        for row in ordered.itertuples(index=False)
    ]


def _verify_r03_inputs() -> tuple[pd.DataFrame, dict[str, Any], str]:
    """Verify only frozen R03 assignments/metadata and opaque train bytes."""
    if _sha256_file(R03_SPLIT_PATH) != R03_SPLIT_FILE_SHA256:
        raise DataContractError("frozen R03 split assignment file SHA-256 mismatch")
    if _sha256_file(R03_MANIFEST_PATH) != R03_MANIFEST_FILE_SHA256:
        raise DataContractError("frozen R03 split manifest file SHA-256 mismatch")
    train_sha = _sha256_file(TRAIN_PATH)
    if train_sha != TRAIN_SHA256:
        raise DataContractError("opaque official train.csv SHA-256 mismatch")

    manifest = json.loads(R03_MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest_body = dict(manifest)
    stored_manifest_hash = manifest_body.pop("manifest_canonical_sha256", None)
    if stored_manifest_hash != "35671200f6cbd71a466343a9312a8aef30b1506cc1db43404729f79a6e98c2d8":
        raise DataContractError("frozen R03 manifest canonical SHA-256 mismatch")
    if _canonical_json_sha256(manifest_body) != stored_manifest_hash:
        raise DataContractError("frozen R03 manifest canonical digest is invalid")

    r03 = read_strict_csv(R03_SPLIT_PATH, R03_COLUMNS)
    folds: list[int] = []
    for value in r03["dev_fold"]:
        try:
            parsed = int(value)
        except ValueError as exc:
            raise DataContractError("R03 dev_fold contains a non-integer value") from exc
        if str(parsed) != value:
            raise DataContractError("R03 dev_fold contains a non-canonical integer")
        folds.append(parsed)
    r03["dev_fold"] = folds
    if len(r03) != 2699 or r03["id"].nunique() != 2699:
        raise DataContractError("R03 assignments must contain 2,699 unique row IDs")
    if r03["prompt_id"].nunique() != 150:
        raise DataContractError("R03 assignments must contain 150 canonical prompt groups")
    if r03["id"].tolist() != sorted(r03["id"].tolist()):
        raise DataContractError("R03 assignments must be sorted by ID")
    if set(r03["partition"]) != {"dev", "prospective_lockbox"}:
        raise DataContractError("R03 assignments contain unknown partition values")
    if not r03.loc[r03["partition"] == "dev", "dev_fold"].isin(range(5)).all():
        raise DataContractError("R03 Dev fold values are invalid")
    if not (r03.loc[r03["partition"] == "prospective_lockbox", "dev_fold"] == -1).all():
        raise DataContractError("R03 legacy Lockbox rows must have dev_fold=-1")
    group_routes = r03.groupby("prompt_id", sort=False).agg(
        partitions=("partition", "nunique"), folds=("dev_fold", "nunique")
    )
    if (group_routes["partitions"] != 1).any() or (group_routes["folds"] != 1).any():
        raise DataContractError("an R03 prompt group crosses partitions or folds")

    canonical_hash = _canonical_json_sha256(_r03_canonical_records(r03))
    if canonical_hash != R03_CANONICAL_SHA256 or manifest.get("canonical_split_sha256") != canonical_hash:
        raise DataContractError("R03 canonical split SHA-256 mismatch")
    if manifest.get("input_sha256") != train_sha:
        raise DataContractError("R03 manifest train.csv digest does not match opaque bytes")
    counts = {
        "total_rows": len(r03),
        "total_prompts": int(r03["prompt_id"].nunique()),
        "dev_rows": int((r03["partition"] == "dev").sum()),
        "dev_prompts": int(r03.loc[r03["partition"] == "dev", "prompt_id"].nunique()),
        "lockbox_rows": int((r03["partition"] == "prospective_lockbox").sum()),
        "lockbox_prompts": int(
            r03.loc[r03["partition"] == "prospective_lockbox", "prompt_id"].nunique()
        ),
    }
    expected = {
        "total_rows": 2699,
        "total_prompts": 150,
        "dev_rows": 2159,
        "dev_prompts": 120,
        "lockbox_rows": 540,
        "lockbox_prompts": 30,
    }
    if counts != expected or any(manifest.get(key) != value for key, value in expected.items()):
        raise DataContractError("R03 frozen structural counts do not match the expected contract")

    # The frozen EDA is Dev-only; it contains no duplicate-component table or IDs.
    eda = json.loads(R03_EDA_PATH.read_text(encoding="utf-8"))
    if (eda.get("canonical_class_count"), eda.get("dev_prompts"), eda.get("dev_rows")) != (
        18,
        120,
        2159,
    ):
        raise DataContractError("R03 Dev-only EDA summary is inconsistent with its split manifest")
    return r03, manifest, train_sha


def _build_split(r03: pd.DataFrame, train_sha: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    prompt_partitions = r03.groupby("prompt_id", sort=False)["partition"].first().to_dict()
    dev_groups = sorted(group for group, part in prompt_partitions.items() if part == "dev")
    legacy_groups = sorted(
        group for group, part in prompt_partitions.items() if part == "prospective_lockbox"
    )
    if len(dev_groups) != 120 or len(legacy_groups) != 30:
        raise DataContractError("R06 requires exactly 120 R03 Dev and 30 legacy groups")

    split_order = sorted(
        dev_groups,
        key=lambda group: (hashlib.sha256((SPLIT_SEED + group).encode("utf-8")).hexdigest(), group),
    )
    dev50_groups = set(split_order[:50])
    holdout_new_groups = set(split_order[50:])
    if dev50_groups & holdout_new_groups or len(holdout_new_groups) != 70:
        raise DataContractError("R06 Dev-50 and Holdout-New groups overlap")

    cv_order = sorted(
        dev50_groups,
        key=lambda group: (hashlib.sha256((CV_SEED + group).encode("utf-8")).hexdigest(), group),
    )
    fold_by_group = {group: index % 5 for index, group in enumerate(cv_order)}
    partition_by_group: dict[str, str] = {}
    partition_by_group.update({group: "dev_50" for group in dev50_groups})
    partition_by_group.update({group: "holdout_new" for group in holdout_new_groups})
    partition_by_group.update({group: "holdout_legacy" for group in legacy_groups})

    rows = []
    for row in r03.itertuples(index=False):
        group = str(row.prompt_id)
        part = partition_by_group[group]
        rows.append(
            {
                "id": str(row.id),
                "prompt_id": group,
                "partition": part,
                "r06_dev_fold": fold_by_group[group] if part == "dev_50" else -1,
                "r03_partition": str(row.partition),
            }
        )
    assignments = pd.DataFrame(rows, columns=R06_COLUMNS).sort_values(
        "id", kind="mergesort"
    ).reset_index(drop=True)
    if assignments["id"].duplicated().any() or len(assignments) != 2699:
        raise DataContractError("R06 split does not conserve all R03 row IDs")

    prompt_table = assignments.groupby("prompt_id", sort=False).agg(
        partitions=("partition", "nunique"), folds=("r06_dev_fold", "nunique")
    )
    if (prompt_table["partitions"] != 1).any() or (prompt_table["folds"] != 1).any():
        raise DataContractError("an R06 prompt group crosses partition or fold")
    group_parts = assignments.drop_duplicates("prompt_id").set_index("prompt_id")["partition"]
    part_groups = group_parts.value_counts().to_dict()
    expected_group_counts = {"dev_50": 50, "holdout_new": 70, "holdout_legacy": 30}
    if part_groups != expected_group_counts:
        raise DataContractError(f"R06 prompt group counts are invalid: {part_groups}")
    fold_prompts = (
        assignments.loc[assignments["partition"] == "dev_50"]
        .groupby("r06_dev_fold")["prompt_id"]
        .nunique()
        .reindex(range(5), fill_value=0)
    )
    if not (fold_prompts == 10).all():
        raise DataContractError("R06 round-robin folds must contain exactly 10 validation prompts")

    partition_rows = assignments["partition"].value_counts().to_dict()
    payload = assignments.to_csv(index=False, columns=list(R06_COLUMNS), lineterminator="\n").encode(
        "utf-8"
    )
    split_sha = hashlib.sha256(payload).hexdigest()
    manifest: dict[str, Any] = {
        "algorithm_version": SPLIT_ALGORITHM,
        "split_seed": SPLIT_SEED,
        "cv_seed": CV_SEED,
        "source_r03_canonical_split_sha256": R03_CANONICAL_SHA256,
        "source_train_opaque_sha256": train_sha,
        "r06_split_path": "research/NTL-R06/artifacts/r06_split_assignments.csv",
        "r06_split_sha256": split_sha,
        "row_counts": {key: int(partition_rows.get(key, 0)) for key in expected_group_counts},
        "prompt_counts": expected_group_counts,
        "holdout_prompt_count": 100,
        "fold_prompt_counts": {str(fold): int(fold_prompts.loc[fold]) for fold in range(5)},
        "folds": {
            str(fold): {
                "validation_prompt_count": 10,
                "training_prompt_count": 40,
            }
            for fold in range(5)
        },
        "cross_partition_prompt_id_overlap_count": 0,
        "known_duplicate_component_cross_partition_count": 0,
        "duplicate_component_evidence_note": (
            "R03 split_manifest.json and dev_eda_summary.json contain no duplicate-component "
            "records or IDs. R06 verified prompt_id group exclusivity across all three partitions; "
            "no known duplicate-component linkage is reported in those frozen summaries."
        ),
        "historical_exposure_note": HISTORICAL_EXPOSURE_NOTE,
        "dev50_projection": {"status": "PENDING"},
    }
    return assignments, manifest


def _write_manifest(manifest: dict[str, Any]) -> None:
    body = dict(manifest)
    body.pop("manifest_canonical_sha256", None)
    body["manifest_canonical_sha256"] = _canonical_json_sha256(body)
    R06_MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    R06_MANIFEST_PATH.write_text(
        json.dumps(body, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )


def generate_r06_split() -> dict[str, Any]:
    """Generate the label-free immutable 50/70/30 prompt split."""
    r03, _r03_manifest, train_sha = _verify_r03_inputs()
    assignments, manifest = _build_split(r03, train_sha)
    R06_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    payload = assignments.to_csv(
        index=False, columns=list(R06_COLUMNS), lineterminator="\n"
    ).encode("utf-8")
    if hashlib.sha256(payload).hexdigest() != manifest["r06_split_sha256"]:
        raise DataContractError("R06 CSV serialization changed during split generation")
    R06_SPLIT_PATH.write_bytes(payload)
    _write_manifest(manifest)
    return manifest


def _read_r06_split_and_manifest() -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        assignment_bytes = R06_SPLIT_PATH.read_bytes()
        manifest = json.loads(R06_MANIFEST_PATH.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DataContractError(f"R06 split artifacts are unavailable: {type(exc).__name__}") from exc
    if not isinstance(manifest, dict):
        raise DataContractError("R06 split manifest must be a JSON object")
    manifest_body = dict(manifest)
    stored_digest = manifest_body.pop("manifest_canonical_sha256", None)
    if not isinstance(stored_digest, str) or _canonical_json_sha256(manifest_body) != stored_digest:
        raise DataContractError("R06 split manifest canonical digest is invalid")
    actual_split_sha = hashlib.sha256(assignment_bytes).hexdigest()
    if actual_split_sha != manifest.get("r06_split_sha256"):
        raise DataContractError("R06 split assignment SHA-256 does not match its manifest")
    if manifest.get("source_r03_canonical_split_sha256") != R03_CANONICAL_SHA256:
        raise DataContractError("R06 split manifest is not bound to the frozen R03 split")

    try:
        decoded = assignment_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise DataContractError("R06 split assignments are not UTF-8") from exc
    reader = csv.reader(io.StringIO(decoded, newline=""), strict=True)
    try:
        header = next(reader)
    except StopIteration as exc:
        raise DataContractError("R06 split assignment file is empty") from exc
    if tuple(header) != R06_COLUMNS:
        raise DataContractError("R06 split assignment columns do not match the frozen contract")
    rows = []
    ids: set[str] = set()
    for row_number, row in enumerate(reader, start=2):
        if len(row) != len(R06_COLUMNS):
            raise DataContractError(f"R06 split row {row_number} has an invalid width")
        record = dict(zip(R06_COLUMNS, row, strict=True))
        if not record["id"] or record["id"] in ids:
            raise DataContractError(f"R06 split row {row_number} has an empty or duplicate ID")
        ids.add(record["id"])
        try:
            fold = int(record["r06_dev_fold"])
        except ValueError as exc:
            raise DataContractError(f"R06 split row {row_number} has invalid fold") from exc
        if str(fold) != record["r06_dev_fold"]:
            raise DataContractError(f"R06 split row {row_number} has non-canonical fold")
        record["r06_dev_fold"] = fold
        rows.append(record)
    frame = pd.DataFrame(rows, columns=R06_COLUMNS)
    if frame["id"].tolist() != sorted(frame["id"].tolist()):
        raise DataContractError("R06 split assignments are not sorted by ID")
    if len(frame) != 2699 or frame["prompt_id"].nunique() != 150:
        raise DataContractError("R06 split assignment structural counts are invalid")
    expected_parts = {"dev_50", "holdout_new", "holdout_legacy"}
    if set(frame["partition"]) != expected_parts:
        raise DataContractError("R06 split contains unknown partitions")
    if not (frame.loc[frame["partition"] == "dev_50", "r06_dev_fold"].isin(range(5))).all():
        raise DataContractError("R06 Dev-50 fold values must be 0 through 4")
    if not (frame.loc[frame["partition"] != "dev_50", "r06_dev_fold"] == -1).all():
        raise DataContractError("R06 holdout folds must be -1")
    group_info = frame.groupby("prompt_id", sort=False).agg(
        partitions=("partition", "nunique"), folds=("r06_dev_fold", "nunique")
    )
    if (group_info["partitions"] != 1).any() or (group_info["folds"] != 1).any():
        raise DataContractError("R06 split contains prompt or fold crossings")
    return frame, manifest


def _support_counts(frame: pd.DataFrame) -> dict[str, int]:
    counts = Counter(frame["model"].tolist())
    return {label: int(counts.get(label, 0)) for label in CANONICAL_LABELS}


def _fold_audit(frame: pd.DataFrame, assignments: pd.DataFrame) -> dict[str, Any]:
    dev_rows = assignments.loc[assignments["partition"] == "dev_50", ["id", "prompt_id", "r06_dev_fold"]]
    joined = frame.merge(dev_rows, on=["id", "prompt_id"], how="left", validate="one_to_one")
    if joined["r06_dev_fold"].isna().any():
        raise DataContractError("loaded Dev row is absent from the authenticated R06 split")
    if set(joined["model"]) != set(CANONICAL_LABELS):
        raise DataContractError("R06 Dev-50 does not contain all canonical classes")
    fold_summary: dict[str, Any] = {}
    expected_groups = set(dev_rows["prompt_id"])
    if frame["prompt_id"].nunique() != 50 or set(frame["prompt_id"]) != expected_groups:
        raise DataContractError("R06 Dev-only loader did not load exactly the Dev-50 prompt whitelist")
    for fold in range(5):
        validation_prompts = set(dev_rows.loc[dev_rows["r06_dev_fold"] == fold, "prompt_id"])
        train_prompts = expected_groups - validation_prompts
        validation = joined.loc[joined["prompt_id"].isin(validation_prompts)]
        training = joined.loc[joined["prompt_id"].isin(train_prompts)]
        if len(validation_prompts) != 10 or len(train_prompts) != 40:
            raise DataContractError(f"R06 fold {fold} has incorrect prompt counts")
        validation_support = _support_counts(validation)
        training_support = _support_counts(training)
        if any(count < 1 for count in validation_support.values()):
            raise DataContractError(f"R06 fold {fold} validation set lacks a canonical class")
        if any(count < 1 for count in training_support.values()):
            raise DataContractError(f"R06 fold {fold} training set lacks a canonical class")
        fold_summary[str(fold)] = {
            "validation_prompts": len(validation_prompts),
            "training_prompts": len(train_prompts),
            "validation_rows": int(len(validation)),
            "training_rows": int(len(training)),
            "validation_class_support": validation_support,
            "training_class_support": training_support,
        }
    return fold_summary


def load_r06_dev_only(
    access_log_path: str | Path = DEFAULT_ACCESS_LOG,
) -> pd.DataFrame:
    """Load only the R06 Dev-50 IDs, streaming past all 100 held-out groups."""
    assignments, manifest = _read_r06_split_and_manifest()
    if _sha256_file(TRAIN_PATH) != TRAIN_SHA256:
        raise DataContractError("opaque official train.csv SHA-256 mismatch")
    if manifest.get("source_train_opaque_sha256") != TRAIN_SHA256:
        raise DataContractError("R06 manifest train.csv digest is not the frozen digest")
    if _sha256_file(R03_MANIFEST_PATH) != R03_MANIFEST_FILE_SHA256:
        raise DataContractError("frozen R03 split manifest changed")

    dev_ids = set(assignments.loc[assignments["partition"] == "dev_50", "id"].tolist())
    holdout_ids = set(assignments.loc[assignments["partition"] != "dev_50", "id"].tolist())
    if len(dev_ids) != len(set(dev_ids)) or dev_ids & holdout_ids:
        raise DataContractError("R06 Dev ID whitelist overlaps the 100-prompt holdout")
    seen_ids: set[str] = set()
    frame = read_csv_filtered_by_id(
        TRAIN_PATH,
        dev_ids,
        id_column="id",
        expected_columns=OFFICIAL_COLUMNS,
        on_record_id=seen_ids.add,
    )
    if seen_ids != set(assignments["id"].tolist()):
        raise DataContractError("streamed official IDs differ from the authenticated R06 assignment")
    if set(frame["id"]) != dev_ids or set(frame["id"]) & holdout_ids:
        raise DataContractError("streaming loader returned IDs outside the Dev-50 whitelist")
    if not frame["model"].isin(CANONICAL_LABELS).all():
        raise DataContractError("R06 Dev-50 contains an unknown canonical label")
    expected_prompt = assignments.set_index("id")["prompt_id"]
    if not frame["id"].map(expected_prompt).reset_index(drop=True).equals(
        frame["prompt_id"].reset_index(drop=True)
    ):
        raise DataContractError("streamed Dev rows do not match the frozen prompt IDs")

    fold_summary = _fold_audit(frame, assignments)
    projection = frame.loc[:, list(OFFICIAL_COLUMNS)].copy()
    projection = projection.merge(
        assignments.loc[
            assignments["partition"] == "dev_50", ["id", "r06_dev_fold"]
        ],
        on="id",
        how="left",
        validate="one_to_one",
    )
    projection["r06_dev_fold"] = projection["r06_dev_fold"].astype("int8")
    projection = projection.sort_values("id", kind="mergesort").reset_index(drop=True)
    table = pa.Table.from_pandas(projection, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata.update(
        {
            b"r06_split_sha256": str(manifest["r06_split_sha256"]).encode("ascii"),
            b"n_dev_prompts": b"50",
            b"holdout_100_excluded": b"true",
        }
    )
    table = table.replace_schema_metadata(metadata)
    PROJECTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, PROJECTION_PATH, compression="zstd", version="2.6")
    projection_sha = _sha256_file(PROJECTION_PATH)

    manifest["dev50_projection"] = {
        "status": "WRITTEN",
        "path": "data/curated/NTL-R06/r06_dev50_projection.parquet",
        "sha256": projection_sha,
        "row_count": int(len(projection)),
        "prompt_count": int(projection["prompt_id"].nunique()),
        "holdout_prompt_count_excluded": 100,
        "holdout_row_count_excluded": int(len(assignments) - len(projection)),
        "class_support": _support_counts(projection),
        "folds": fold_summary,
        "parquet_schema_metadata": {
            "r06_split_sha256": manifest["r06_split_sha256"],
            "n_dev_prompts": 50,
            "holdout_100_excluded": True,
        },
        "historical_exposure_note": HISTORICAL_EXPOSURE_NOTE,
    }
    manifest["dev50_projection_sha256"] = projection_sha
    _write_manifest(manifest)

    event = {
        "event": "r06_dev50_streaming_read",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "r06_split_sha256": manifest["r06_split_sha256"],
        "lockbox_opened": False,
        "holdout_100_opened": False,
        "n_rows_loaded": int(len(projection)),
    }
    log_path = Path(access_log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
    return projection


def main() -> None:
    manifest = generate_r06_split()
    projection = load_r06_dev_only()
    print(
        json.dumps(
            {
                "r06_split_sha256": manifest["r06_split_sha256"],
                "prompt_counts": manifest["prompt_counts"],
                "row_counts": manifest["row_counts"],
                "dev50_projection_rows": len(projection),
                "dev50_projection_prompts": int(projection["prompt_id"].nunique()),
                "fold_prompt_counts": manifest["fold_prompt_counts"],
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
