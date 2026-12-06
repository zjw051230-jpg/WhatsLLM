"""Validate the downloaded N08 Kaggle v1 visible FAST_COMMIT artifact."""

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
RUN = ROOT / "reproduction/runs/NTL-R01/N08"
OUTPUT = RUN / "kaggle-v1/output"
OFFICIAL = ROOT / "reproduction/data/official"
LOCAL = HERE / "fast-commit-placeholder.parquet"
OUT = RUN / "kaggle-v1/output-validation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    remote = pd.read_parquet(OUTPUT / "submission.parquet")
    test = pd.read_csv(OFFICIAL / "test.csv")
    train = pd.read_csv(OFFICIAL / "train.csv", usecols=["model"])
    proof = json.loads((OUTPUT / "variant-proof.json").read_text())
    final = json.loads((OUTPUT / "final_verification.json").read_text())
    events = json.loads((OUTPUT / "ntl-r01-n08-compat.log").read_text())

    # The source's cell 39 explicitly writes every test ID as gpt-5.5 in FAST_COMMIT.
    local = pd.DataFrame({"id": test["id"].astype(str), "model": "gpt-5.5"})
    local.to_parquet(LOCAL, index=False)
    remote_text = remote.astype(str)
    local_text = local[remote.columns].astype(str)
    checks = {
        "schema_id_model": remote.columns.tolist() == ["id", "model"],
        "row_count_matches_public_test_and_proof": len(remote) == len(test) == int(proof["rows"]) == int(final["rows"]),
        "unique_ids": bool(remote["id"].is_unique),
        "id_order_matches_official_test": remote["id"].astype(str).tolist() == test["id"].astype(str).tolist(),
        "no_nulls": not bool(remote[["id", "model"]].isna().any().any()),
        "labels_in_official_train_classes": set(remote["model"].astype(str)) <= set(train["model"].astype(str)),
        "matches_source_fast_commit_placeholder": remote_text.equals(local_text),
        "all_rows_are_gpt_5_5_placeholder": bool(remote["model"].astype(str).eq("gpt-5.5").all()),
        "variant_proof_sha_matches_parquet": proof["sha256"] == sha256(OUTPUT / "submission.parquet"),
        "final_verification_sha_matches_parquet": final["sha256"] == sha256(OUTPUT / "submission.parquet"),
        "fast_commit_branch_confirmed_in_log": any("FAST_COMMIT True" in item["data"] for item in events),
    }
    if not all(checks.values()):
        raise AssertionError(f"N08 Kaggle output validation failed: {checks}")

    markers = (
        "sources checked:", "optional inputs:", "input roots checked:", "FAST_COMMIT True",
        "svc pool rows", "external rows", "V1 checks OK", "ntl-segrun: tokenized",
        "segment layers", "done. load", "PB115", "Residual, Guard", "[PASS] Schema",
    )
    selected = []
    for item in events:
        message = item["data"].replace("\\u003c", "<").replace("\\u003e", ">")
        if any(marker in message for marker in markers):
            selected.append({
                "seconds": float(item["time"]),
                "stream": item["stream_name"],
                "message": message.strip(),
            })

    result = {
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "remote": {"kernel": "zhangjiaweii/ntl-r01-n08-compat", "version": "v1"},
        "evaluation": {
            "visible_preview_artifact_gate": "PASS",
            "component_smoke_gate": "PASS_WITH_KNOWN_RISK",
            "full_n08_reproduction": "INCONCLUSIVE",
            "scope": "FAST_COMMIT wrote three gpt-5.5 placeholders. Source/model mounts and a single GLM Flash segment GPU smoke were observed; the full ensemble and full 25-segment likelihood inference did not run. No competition score was produced.",
        },
        "checks": checks,
        "artifact": {
            "path": "reproduction/runs/NTL-R01/N08/kaggle-v1/output/submission.parquet",
            "sha256": sha256(OUTPUT / "submission.parquet"),
            "bytes": (OUTPUT / "submission.parquet").stat().st_size,
            "rows": len(remote),
            "columns": remote.columns.tolist(),
            "predictions": remote_text.to_dict("records"),
            "local_placeholder_parquet_sha256": sha256(LOCAL),
            "values_match_local_placeholder": checks["matches_source_fast_commit_placeholder"],
            "parquet_byte_hashes_equal": sha256(OUTPUT / "submission.parquet") == sha256(LOCAL),
        },
        "component_smokes": {
            "input_mounts": "35 data/kernel sources had zero absent; 9 models had zero missing; one optional ntl_generated*.csv pattern had no hit.",
            "prefit_core": "Smoke on three public rows; the FAST_COMMIT labels were not replaced by these scores.",
            "glm": "Inventory check passed for 6 Flash + 19 GLM shards and the runner/runtime. One Flash segment [0,8) ran on CUDA0/CUDA1 for 3 texts / 397 token rows; load 177.0s, compute 3.3s, no non-finite or fp16-overflow values reported. This is not all-segment inference.",
            "pb115_and_stage3": "No PB115 or Stage3 synthetic smoke marker appeared in the N08 log; FAST_COMMIT skipped these scoring stages.",
        },
        "evidence": {
            "official_test_sha256": sha256(OFFICIAL / "test.csv"),
            "official_train_sha256": sha256(OFFICIAL / "train.csv"),
            "deploy_notebook_sha256": sha256(next((RUN / "deploy-compat").glob("*.ipynb"))),
            "variant_proof_sha256": sha256(OUTPUT / "variant-proof.json"),
            "final_verification_sha256": sha256(OUTPUT / "final_verification.json"),
            "kaggle_log_sha256": sha256(OUTPUT / "ntl-r01-n08-compat.log"),
            "log_max_event_seconds": max(float(item["time"]) for item in events),
            "selected_log_events": selected,
            "local_validation_environment": {
                "python": platform.python_version(),
                "pandas": pd.__version__,
                "pyarrow": pyarrow.__version__,
            },
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"evaluation": result["evaluation"], "checks": checks, "artifact": result["artifact"], "log_max_event_seconds": result["evidence"]["log_max_event_seconds"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
