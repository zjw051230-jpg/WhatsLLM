"""Validate the downloaded N02 Kaggle v1 output and summarize its smoke evidence."""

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
RUN = ROOT / "reproduction/runs/NTL-R01/N02"
OUTPUT = RUN / "kaggle-v1/output"
OFFICIAL = ROOT / "reproduction/data/official"
OUT = RUN / "kaggle-v1/output-validation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    remote = pd.read_parquet(OUTPUT / "submission.parquet")
    local = pd.read_parquet(HERE / "fast-commit-placeholder.parquet")
    test = pd.read_csv(OFFICIAL / "test.csv")
    train = pd.read_csv(OFFICIAL / "train.csv", usecols=["model"])
    diag = json.loads((OUTPUT / "commit_diag.json").read_text())
    log_events = json.loads((OUTPUT / "ntl-r01-n02-repro.log").read_text())

    checks = {
        "schema_id_model": remote.columns.tolist() == ["id", "model"],
        "row_count_matches_public_test": len(remote) == len(test) == 3,
        "unique_ids": bool(remote["id"].is_unique),
        "id_order_matches_public_test": remote["id"].astype(str).tolist() == test["id"].astype(str).tolist(),
        "no_nulls": not bool(remote[["id", "model"]].isna().any().any()),
        "labels_in_official_train_classes": set(remote["model"].astype(str)) <= set(train["model"].astype(str)),
        "matches_local_fast_commit_placeholder": remote.astype(str).equals(local[remote.columns].astype(str)),
        "all_three_predictions_are_gpt_5_5_placeholder": bool(remote["model"].astype(str).eq("gpt-5.5").all()),
    }
    if not all(checks.values()):
        raise AssertionError(f"N02 Kaggle output validation failed: {checks}")

    text_events = []
    for item in log_events:
        message = item["data"].replace("\\u003c", "<").replace("\\u003e", ">")
        if any(token in message for token in ("FAST_COMMIT", "split-mid:", "segment layers", "3 texts, 397 rows", "done. load", "V1 checks OK", "PB115 Calibrated", "Residual, Guard", "[PASS] Schema")):
            text_events.append({"seconds": float(item["time"]), "stream": item["stream_name"], "message": message.strip()})

    result = {
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "remote": {"kernel": "zhangjiaweii/ntl-r01-n02-repro", "version": "v1"},
        "evaluation": {
            "visible_preview_artifact_gate": "PASS",
            "component_smoke_gate": "PASS_WITH_KNOWN_RISK",
            "full_n02_reproduction": "INCONCLUSIVE",
            "scope": "FAST_COMMIT produced three gpt-5.5 placeholders. Separate GPU and synthetic component smokes ran; full 25-segment likelihood and final model inference did not run.",
        },
        "checks": checks,
        "artifact": {
            "path": "reproduction/runs/NTL-R01/N02/kaggle-v1/output/submission.parquet",
            "sha256": sha256(OUTPUT / "submission.parquet"),
            "bytes": (OUTPUT / "submission.parquet").stat().st_size,
            "rows": len(remote),
            "columns": remote.columns.tolist(),
            "predictions": remote.astype(str).to_dict("records"),
            "local_placeholder_parquet_sha256": sha256(HERE / "fast-commit-placeholder.parquet"),
            "values_match_local_placeholder": checks["matches_local_fast_commit_placeholder"],
            "parquet_byte_hashes_equal": sha256(OUTPUT / "submission.parquet") == sha256(HERE / "fast-commit-placeholder.parquet"),
        },
        "gpu_environment": {key: diag.get(key) for key in ("python", "torch", "cuda", "gpu_count", "gpu_name", "bitsandbytes", "sklearn", "lightgbm", "transformers", "gsq_wheels")},
        "component_smokes": {
            "v1_glm_flash_segment": {
                "reported": diag.get("v1_smoke"),
                "summary": "3 unlabeled texts / 397 token rows; first [0,8) segment path; load 103.7s, compute 3.1s; finite fp16-range state; not all 25 GLM segments.",
            },
            "pb115": "Synthetic-likelihood smoke returned a finite (5,18) output; not held-out scoring.",
            "stage3": "Synthetic Residual/Guard/Canonical Typo/GPTTrio smoke ran on 3 synthetic rows; not the final submission path.",
        },
        "evidence": {
            "official_test_sha256": sha256(OFFICIAL / "test.csv"),
            "official_train_sha256": sha256(OFFICIAL / "train.csv"),
            "notebook_sha256": sha256(RUN / "deploy/0-730-residual-sibling-gating-pb115-hybrid.ipynb"),
            "commit_diag_sha256": sha256(OUTPUT / "commit_diag.json"),
            "kaggle_log_sha256": sha256(OUTPUT / "ntl-r01-n02-repro.log"),
            "log_max_event_seconds": max(float(item["time"]) for item in log_events),
            "selected_log_events": text_events,
            "local_validation_environment": {"python": platform.python_version(), "pandas": pd.__version__, "pyarrow": pyarrow.__version__},
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"evaluation": result["evaluation"], "checks": checks, "gpu_environment": result["gpu_environment"], "artifact": result["artifact"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
