"""Validate the downloaded N03 Kaggle v1 output against the public contract."""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import datetime
from pathlib import Path

import pandas as pd
import pyarrow


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUN = ROOT / "reproduction/runs/NTL-R01/N03"
OUTPUT = RUN / "kaggle-v1/output"
OFFICIAL = ROOT / "reproduction/data/official"
OUT = RUN / "kaggle-v1/output-validation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    remote = pd.read_parquet(OUTPUT / "submission.parquet")
    local = pd.read_parquet(HERE / "preview_submission.parquet")
    test = pd.read_csv(OFFICIAL / "test.csv")
    train = pd.read_csv(OFFICIAL / "train.csv", usecols=["model"])
    proof = json.loads((OUTPUT / "variant-proof.json").read_text())
    kaggle_log = json.loads((OUTPUT / "ntl-r01-n03-repro.log").read_text())

    exact_schema = remote.columns.tolist() == ["id", "model"]
    rows_match = len(remote) == len(test) == int(proof["rows"])
    ids_unique = bool(remote["id"].is_unique)
    id_order_match = remote["id"].astype(str).tolist() == test["id"].astype(str).tolist()
    no_nulls = not bool(remote[["id", "model"]].isna().any().any())
    labels_valid = set(remote["model"].astype(str)) <= set(train["model"].astype(str))
    local_values_match = remote.astype(str).equals(local[remote.columns].astype(str))
    proof_hash_match = proof["sha256"] == sha256(OUTPUT / "submission.parquet")
    checks = {
        "schema_id_model": exact_schema,
        "row_count_matches_public_test": rows_match,
        "unique_ids": ids_unique,
        "id_order_matches_public_test": id_order_match,
        "no_nulls": no_nulls,
        "labels_in_official_train_classes": labels_valid,
        "prediction_values_match_local_fast_preview": local_values_match,
        "proof_sha256_matches_parquet_bytes": proof_hash_match,
    }
    if not all(checks.values()):
        raise AssertionError(f"Kaggle output validation failed: {checks}")

    result = {
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "remote": {"kernel": "zhangjiaweii/ntl-r01-n03-repro", "version": "v1"},
        "evaluation": {
            "preview_artifact_gate": "PASS",
            "full_n03_reproduction": "INCONCLUSIVE",
            "scope": "Kaggle completed the visible 3-row FAST_COMMIT preview. This is not full GLM inference or a competition score.",
        },
        "variant_proof": proof,
        "checks": checks,
        "artifact": {
            "path": "reproduction/runs/NTL-R01/N03/kaggle-v1/output/submission.parquet",
            "sha256": sha256(OUTPUT / "submission.parquet"),
            "bytes": (OUTPUT / "submission.parquet").stat().st_size,
            "rows": len(remote),
            "columns": remote.columns.tolist(),
            "predictions": remote.astype(str).to_dict("records"),
            "local_preview_parquet_sha256": sha256(HERE / "preview_submission.parquet"),
            "values_match_local_preview": local_values_match,
            "parquet_byte_hashes_equal": sha256(OUTPUT / "submission.parquet") == sha256(HERE / "preview_submission.parquet"),
        },
        "evidence": {
            "official_test_sha256": sha256(OFFICIAL / "test.csv"),
            "official_train_sha256": sha256(OFFICIAL / "train.csv"),
            "notebook_sha256": sha256(RUN / "deploy/0-730-the-model-lineup.ipynb"),
            "variant_proof_sha256": sha256(OUTPUT / "variant-proof.json"),
            "kaggle_log_max_event_seconds": max(float(item["time"]) for item in kaggle_log),
            "environment": {"python": platform.python_version(), "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"evaluation": result["evaluation"], "checks": checks, "artifact": result["artifact"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
