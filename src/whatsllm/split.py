"""Deterministic prompt-level prospective lockbox split generation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .schema import CANONICAL_LABELS, DataContractError, validate_official_train_df
from .csv_utils import read_strict_csv


ALGORITHM_VERSION = "NTL-R03-SHA256-PROMPT-LOCKBOX-V1"
SPLIT_SEED = "NTL-R03-PROSPECTIVE-LOCKBOX-V1"
SPLIT_COLUMNS = ("id", "prompt_id", "partition", "dev_fold")
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json_hash(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _manifest_with_hash(manifest: dict[str, Any]) -> dict[str, Any]:
    payload = dict(manifest)
    payload["manifest_canonical_sha256"] = _canonical_json_hash(manifest)
    return payload


def _input_path_label(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _canonical_assignments(assignments: pd.DataFrame) -> list[dict[str, Any]]:
    ordered = assignments.sort_values("id", kind="mergesort")
    return [
        {
            "id": str(row.id),
            "prompt_id": str(row.prompt_id),
            "partition": str(row.partition),
            "dev_fold": int(row.dev_fold),
        }
        for row in ordered.itertuples(index=False)
    ]


def generate_split(
    train_df: pd.DataFrame,
    *,
    input_path: str | Path,
    input_sha256: str,
    strict_contract: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create and validate the predeclared split using prompt IDs only."""

    validate_official_train_df(train_df, strict_contract=strict_contract)
    if train_df["id"].map(lambda value: not isinstance(value, (str, int, np.integer))).any():
        raise DataContractError("official train id values must be strings or integers")
    if train_df["prompt_id"].map(
        lambda value: not isinstance(value, (str, int, np.integer))
    ).any():
        raise DataContractError("official train prompt_id values must be strings or integers")

    prompt_ids = sorted({str(value) for value in train_df["prompt_id"].tolist()})
    prompt_order = sorted(
        prompt_ids,
        key=lambda prompt_id: (
            hashlib.sha256(f"{SPLIT_SEED}::{prompt_id}".encode("utf-8")).hexdigest(),
            prompt_id,
        ),
    )
    if strict_contract and len(prompt_order) != 150:
        raise DataContractError(f"split requires 150 prompts; received {len(prompt_order)}")

    prompt_assignment: dict[str, tuple[str, int]] = {}
    for index, prompt_id in enumerate(prompt_order[:30]):
        prompt_assignment[prompt_id] = ("prospective_lockbox", -1)
    for index, prompt_id in enumerate(prompt_order[30:]):
        prompt_assignment[prompt_id] = ("dev", index % 5)

    assignments = pd.DataFrame(
        {
            "id": train_df["id"].map(str),
            "prompt_id": train_df["prompt_id"].map(str),
        }
    )
    assignments["partition"] = assignments["prompt_id"].map(
        lambda prompt_id: prompt_assignment[prompt_id][0]
    )
    assignments["dev_fold"] = assignments["prompt_id"].map(
        lambda prompt_id: prompt_assignment[prompt_id][1]
    ).astype("int64")
    assignments = assignments.loc[:, SPLIT_COLUMNS].sort_values(
        "id", kind="mergesort"
    ).reset_index(drop=True)

    canonical_records = _canonical_assignments(assignments)
    canonical_split_sha256 = _canonical_json_hash(canonical_records)
    joined = train_df[["id", "prompt_id", "model"]].copy()
    joined["id"] = joined["id"].map(str)
    joined["prompt_id"] = joined["prompt_id"].map(str)
    joined = joined.merge(assignments, on=["id", "prompt_id"], how="left", validate="one_to_one")
    if joined["partition"].isna().any() or joined["dev_fold"].isna().any():
        raise DataContractError("one or more official rows were not assigned exactly once")
    if joined["id"].duplicated().any() or len(joined) != len(train_df):
        raise DataContractError("split does not cover every official id exactly once")

    prompt_routes = assignments.groupby("prompt_id", sort=False).agg(
        route_count=("partition", "nunique"), fold_count=("dev_fold", "nunique")
    )
    if (prompt_routes["route_count"] != 1).any() or (prompt_routes["fold_count"] != 1).any():
        raise DataContractError("one or more prompts cross split partitions or folds")

    dev_assignments = assignments.loc[assignments["partition"] == "dev"]
    lockbox_assignments = assignments.loc[
        assignments["partition"] == "prospective_lockbox"
    ]
    dev_fold_prompt_counts = (
        dev_assignments.groupby("dev_fold")["prompt_id"].nunique().reindex(range(5), fill_value=0)
    )
    dev_fold_row_counts = (
        dev_assignments.groupby("dev_fold").size().reindex(range(5), fill_value=0)
    )
    lockbox_labels = set(
        joined.loc[joined["partition"] == "prospective_lockbox", "model"].tolist()
    )
    if strict_contract:
        if len(assignments) != 2699 or assignments["prompt_id"].nunique() != 150:
            raise DataContractError("split failed its 2,699-row / 150-prompt structural contract")
        if dev_assignments["prompt_id"].nunique() != 120:
            raise DataContractError("Dev split failed its 120-prompt contract")
        if lockbox_assignments["prompt_id"].nunique() != 30:
            raise DataContractError("prospective lockbox failed its 30-prompt contract")
        if set(dev_fold_prompt_counts.tolist()) != {24}:
            raise DataContractError("each Dev fold must contain exactly 24 prompts")
        if not set(dev_fold_row_counts.index.tolist()) == set(range(5)):
            raise DataContractError("all five Dev folds must be present")
        for fold in range(5):
            fold_prompts = set(
                dev_assignments.loc[dev_assignments["dev_fold"] == fold, "prompt_id"]
            )
            fold_labels = set(
                joined.loc[
                    (joined["partition"] == "dev")
                    & (joined["dev_fold"] == fold)
                    & joined["prompt_id"].isin(fold_prompts),
                    "model",
                ]
            )
            if fold_labels != set(CANONICAL_LABELS):
                raise DataContractError(f"Dev fold {fold} does not cover all 18 labels")
        if lockbox_labels != set(CANONICAL_LABELS):
            raise DataContractError("prospective lockbox does not cover all 18 labels")
        if (dev_fold_prompt_counts != 24).any():
            raise DataContractError("Dev fold prompt counts must all equal 24")
    elif lockbox_labels != set(CANONICAL_LABELS):
        raise DataContractError("prospective lockbox does not cover all 18 labels")

    manifest = {
        "algorithm_version": ALGORITHM_VERSION,
        "seed": SPLIT_SEED,
        "input_path": _input_path_label(input_path),
        "input_sha256": input_sha256,
        "canonical_split_sha256": canonical_split_sha256,
        "canonical_labels": list(CANONICAL_LABELS),
        "total_rows": int(len(assignments)),
        "total_prompts": int(assignments["prompt_id"].nunique()),
        "dev_rows": int(len(dev_assignments)),
        "dev_prompts": int(dev_assignments["prompt_id"].nunique()),
        "lockbox_rows": int(len(lockbox_assignments)),
        "lockbox_prompts": int(lockbox_assignments["prompt_id"].nunique()),
        "dev_fold_row_counts": {
            str(fold): int(dev_fold_row_counts.loc[fold]) for fold in range(5)
        },
        "dev_fold_prompt_counts": {
            str(fold): int(dev_fold_prompt_counts.loc[fold]) for fold in range(5)
        },
        "lockbox_all_18_classes_covered": bool(lockbox_labels == set(CANONICAL_LABELS)),
        "historical_exposure_disclosure": (
            "All 150 prompts were observed in R01/R02. The 30-prompt partition is a "
            "prospective lockbox for R03 and later preregistered work, not an unseen "
            "independent test set."
        ),
    }
    return assignments, _manifest_with_hash(manifest)


def _read_official_train(train_csv: str | Path) -> pd.DataFrame:
    return read_strict_csv(train_csv, ("id", "prompt_id", "text", "model"))


def write_split_artifacts(
    train_csv: str | Path,
    *,
    artifact_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Write the public, label-free assignment table and canonical manifest."""

    train_df = _read_official_train(train_csv)
    validate_official_train_df(train_df, strict_contract=True)
    assignments, manifest = generate_split(
        train_df,
        input_path=train_csv,
        input_sha256=sha256_file(train_csv),
        strict_contract=True,
    )
    out_dir = Path(artifact_dir) if artifact_dir else PROJECT_ROOT / "research/NTL-R03/artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(
        out_dir / "split_assignments.csv",
        index=False,
        columns=list(SPLIT_COLUMNS),
        lineterminator="\n",
    )
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def verify_split_reproducibility(train_csv: str | Path) -> dict[str, Any]:
    """Regenerate twice, shuffling source rows in the second pass."""

    train_df = _read_official_train(train_csv)
    validate_official_train_df(train_df, strict_contract=True)
    input_hash = sha256_file(train_csv)
    _, first_manifest = generate_split(
        train_df,
        input_path=train_csv,
        input_sha256=input_hash,
        strict_contract=True,
    )
    shuffled = train_df.sample(
        frac=1.0, random_state=20261207, ignore_index=True
    )
    _, second_manifest = generate_split(
        shuffled,
        input_path=train_csv,
        input_sha256=input_hash,
        strict_contract=True,
    )
    if first_manifest["canonical_split_sha256"] != second_manifest["canonical_split_sha256"]:
        raise DataContractError("split hash changed after shuffling input row order")
    if first_manifest["manifest_canonical_sha256"] != second_manifest["manifest_canonical_sha256"]:
        raise DataContractError("canonical split manifest hash changed after row shuffle")
    return {
        "reproducible": True,
        "second_input_order_shuffled": True,
        "canonical_split_sha256": first_manifest["canonical_split_sha256"],
        "manifest_canonical_sha256": first_manifest["manifest_canonical_sha256"],
    }
