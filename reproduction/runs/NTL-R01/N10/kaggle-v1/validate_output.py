"""Validate the downloaded N10 Kaggle compatibility-run artifact."""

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
RUN = ROOT / "reproduction/runs/NTL-R01/N10"
OUTPUT = RUN / "kaggle-v1/output/after-queue-run-2026-12-06"
OFFICIAL = ROOT / "reproduction/data/official"
OUT = RUN / "kaggle-v1/output-validation.json"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_log() -> list[dict]:
    events = []
    for line in (OUTPUT / "kernel.log").read_text(errors="replace").splitlines():
        candidate = line.lstrip(", \t")
        try:
            event = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and "data" in event:
            events.append(event)
    return events


def main() -> None:
    remote_path = OUTPUT / "submission.parquet"
    log_path = OUTPUT / "kernel.log"
    remote = pd.read_parquet(remote_path)
    test = pd.read_csv(OFFICIAL / "test.csv")
    train = pd.read_csv(OFFICIAL / "train.csv", usecols=["model"])
    events = parse_log()
    messages = [str(e["data"]) for e in events]
    text = "\n".join(messages)

    checks = {
        "schema_id_model": remote.columns.tolist() == ["id", "model"],
        "row_count_matches_public_test": len(remote) == len(test) == 3,
        "unique_ids": bool(remote["id"].is_unique),
        "id_order_matches_official_test": remote["id"].astype(str).tolist()
        == test["id"].astype(str).tolist(),
        "no_nulls": not bool(remote[["id", "model"]].isna().any().any()),
        "labels_in_official_train_classes": set(remote["model"].astype(str))
        <= set(train["model"].astype(str)),
        "fast_commit_branch_confirmed": "FAST_COMMIT True" in text,
        "all_rows_are_gpt_5_5_placeholder": bool(
            remote["model"].astype(str).eq("gpt-5.5").all()
        ),
        "glm_runner_segment_smoke_confirmed": "V1 checks OK: ntl-glm-prefix-ab binary + CUDA 13 libs" in text,
        "pb115_synthetic_smoke_confirmed": "PB115 end-to-end smoke ok" in text,
        "stage3_basic_helper_smoke_marker_found": "Residual, All-GLM-Out Guard" in text,
    }

    peers = {}
    for name in ("N02", "N08"):
        peer_path = ROOT / f"reproduction/runs/NTL-R01/{name}/kaggle-v1/output/submission.parquet"
        if peer_path.exists():
            peer = pd.read_parquet(peer_path)
            peers[name] = {
                "path": str(peer_path.relative_to(ROOT)),
                "same_rows": remote.astype(str).equals(peer.astype(str)),
                "same_sha256": sha256(remote_path) == sha256(peer_path),
                "sha256": sha256(peer_path),
            }

    selected_markers = (
        "FAST_COMMIT True", "ggml_cuda_init: failed", "tokenized 3 texts",
        "segment layers", "done. load", "V1 checks OK", "PB115 end-to-end smoke",
        "Residual, All-GLM-Out Guard", "__results__.html",
    )
    selected = []
    for event in events:
        message = str(event["data"]).replace("\\u003c", "<").replace("\\u003e", ">")
        if any(marker in message for marker in selected_markers):
            selected.append({
                "seconds": float(event.get("time", 0)),
                "stream": event.get("stream_name"),
                "message": message.strip(),
            })

    if not all(checks.values()):
        raise AssertionError(f"N10 output validation failed: {checks}")

    result = {
        "checked_at_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "remote": {"kernel": "zhangjiaweii/ntl-r01-n10-compat", "version": "v1", "status": "COMPLETE"},
        "evaluation": {
            "visible_preview_artifact_gate": "PASS",
            "compatibility_smokes": "PASS_WITH_KNOWN_RISK",
            "full_n10_reproduction": "INCONCLUSIVE",
            "scope": "FAST_COMMIT wrote three gpt-5.5 placeholders. One Flash segment GPU smoke and a synthetic PB115 head smoke completed. The Stage 3 log marker covers only a finite Residual output and fable_return length check, not the sibling/typographic branches. The complete 25-segment likelihood and full ensemble did not run. No competition score was produced.",
        },
        "checks": checks,
        "artifact": {
            "path": str(remote_path.relative_to(ROOT)),
            "sha256": sha256(remote_path),
            "bytes": remote_path.stat().st_size,
            "rows": len(remote),
            "columns": remote.columns.tolist(),
            "predictions": remote.astype(str).to_dict("records"),
            "peer_fast_commit_outputs": peers,
        },
        "component_smokes": {
            "glm": "The log inventories 6 Flash + 19 GLM segments. ntl-segrun processed one Flash segment [0,8) of 45 layers for 3 texts / 397 rows; load 25.5s, compute 39.9s. CUDA 13 library and runner checks passed. Separate ggml loader attempts emitted a driver/runtime mismatch warning; that path is not cleared by this smoke.",
            "pb115": "Synthetic end-to-end shape (5,18); tp18=10.0140681479, w18=0.1497892742, tp3=5.2384205701, w3=0.2290766814, hybrid_alpha=0.5. These are synthetic smoke values, not a score.",
            "stage3": "FAST_COMMIT's else branch checked finite Residual output for three public rows and fable_return output length only. It did not exercise sibling odds, GLM guard transitions, typography, contraction adjustment, or deduplication.",
        },
        "evidence": {
            "official_test_sha256": sha256(OFFICIAL / "test.csv"),
            "official_train_sha256": sha256(OFFICIAL / "train.csv"),
            "deploy_notebook_sha256": sha256(next((RUN / "deploy-compat").glob("*.ipynb"))),
            "original_notebook_sha256": sha256(next((RUN / "original").glob("*.ipynb"))),
            "kaggle_log_sha256": sha256(log_path),
            "kaggle_short_log_sha256": sha256(OUTPUT / "ntl-r01-n10-compat.log"),
            "log_max_event_seconds": max(float(event.get("time", 0)) for event in events),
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
