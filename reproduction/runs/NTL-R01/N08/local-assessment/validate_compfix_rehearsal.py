#!/usr/bin/env python3
"""Validate the N08 compfix private rehearsal without scoring train labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUN = ROOT / "reproduction/runs/NTL-R01/N08/kaggle-v1/compfix-run-2026-12-06"
LOCAL_NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N08/deploy-rehearsal-compfix/name-that-llm-sibling-odds.ipynb"
TRAIN = ROOT / "reproduction/data/official/train.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_events(path: Path) -> list[dict]:
    events = []
    for line in path.read_text(errors="replace").splitlines():
        candidate = line.lstrip(", \t")
        try:
            event = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and "data" in event:
            events.append(event)
    return events


def cell_sources_match(local_path: Path, remote_path: Path) -> bool:
    local = json.loads(local_path.read_text())
    remote = json.loads(remote_path.read_text())
    local_cells = ["".join(cell.get("source", [])) for cell in local["cells"]]
    remote_cells = ["".join(cell.get("source", [])) for cell in remote["cells"]]
    return local_cells == remote_cells


def notebook_has_original_comp_weight(path: Path) -> bool:
    notebook = json.loads(path.read_text())
    source = "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    )
    return "'--comp_w', '0.15'" in source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=RUN,
                        help="directory downloaded from the completed compfix kernel")
    parser.add_argument("--remote-notebook", type=Path,
                        help="optional notebook pulled back from Kaggle for cell-source identity")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()

    required = {
        "stage1": run_dir / "v1/stack_submission.parquet",
        "v1": run_dir / "v1/v1_submission.parquet",
        "final": run_dir / "submission.parquet",
        "v1_report": run_dir / "v1/report.json",
        "flash_timing": run_dir / "v1/flash_timing.json",
        "glm53_timing": run_dir / "v1/glm53_timing.json",
        "final_verification": run_dir / "final_verification.json",
        "variant_proof": run_dir / "variant-proof.json",
        "comp_logit": run_dir / "comp_logit.npy",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    logs = list(dict.fromkeys([*sorted(run_dir.glob("*n08*compfix*.log")),
                               *sorted(run_dir.glob("*.log"))]))
    if not logs:
        missing.append("<one downloaded N08 execution .log>")
    if missing:
        raise FileNotFoundError("incomplete compfix output; missing: " + ", ".join(missing))
    log_path = logs[0]

    train = pd.read_csv(TRAIN, dtype={"id": str})
    expected = train.sample(n=200, random_state=0)[["id", "text"]]
    labels = set(train.model.astype(str))
    frames = {name: pd.read_parquet(required[name]) for name in ("stage1", "v1", "final")}
    contracts = {}
    for stage, frame in frames.items():
        contracts[stage] = {
            "rows_200": len(frame) == 200,
            "columns_id_model": frame.columns.tolist() == ["id", "model"],
            "unique_ids": bool(frame.id.is_unique),
            "no_nulls": not bool(frame[["id", "model"]].isna().any().any()),
            "official_classes_only": bool(frame.model.astype(str).isin(labels).all()),
            "ids_and_order_match_fixed_train_sample": frame.id.astype(str).tolist()
            == expected.id.astype(str).tolist(),
            "sha256": sha256(required[stage]),
        }

    report = json.loads(required["v1_report"].read_text())
    flash = json.loads(required["flash_timing"].read_text())
    glm53 = json.loads(required["glm53_timing"].read_text())
    final_verify = json.loads(required["final_verification"].read_text())
    proof = json.loads(required["variant_proof"].read_text())
    comp = np.load(required["comp_logit"], allow_pickle=False)
    events = parse_events(log_path)
    text = "\n".join(str(event["data"]) for event in events)
    runtime = max((float(event.get("time", 0)) for event in events), default=0.0)

    member = {
        "comp_stack_exit_zero": "comp stack exit code 0" in text,
        "comp_stack_done_marker": "COMP STACK DONE" in text,
        "main_infer_exit_zero": "infer exit code 0" in text,
        "no_comp_skipped_marker": "COMP SKIPPED: no stack output" not in text,
        "comp_output_shape_200_by_18": list(comp.shape) == [200, 18],
        "comp_output_finite": bool(np.isfinite(comp).all()),
        "comp_weight_0_15_in_candidate": notebook_has_original_comp_weight(LOCAL_NOTEBOOK),
    }
    v1 = {
        "status_applied": report.get("status") == "applied",
        "query_rows_200": report.get("n_texts") == 200,
        "at_least_50_selected": report.get("n_selected", 0) >= 50,
        "selected_equals_blended": report.get("n_selected") == report.get("n_blended"),
        "flash_completed_all_selected": flash.get("n_done") == report.get("n_selected"),
        "glm53_completed_all_selected": glm53.get("n_done") == report.get("n_selected"),
        "flash_no_shrinks": flash.get("shrinks") == [],
        "glm53_no_shrinks": glm53.get("shrinks") == [],
    }
    v1_summary = {
        "selected_count": report.get("n_selected"),
        "elapsed_seconds": report.get("total_s"),
        "flash_seconds": report.get("times", {}).get("flash"),
        "glm53_seconds": report.get("times", {}).get("glm53"),
    }
    log_checks = {
        "fast_commit_disabled": "FAST_COMMIT False" in text,
        "members_no_failure": "members failed: none" in text,
        "glm_segments_passed": "V1 checks OK:" in text,
        "stage3_completed": "V2 Post-Processing Complete:" in text,
    }
    output = {
        "final_verification_rows_200": final_verify.get("rows") == 200,
        "final_verification_schema": final_verify.get("columns") == ["id", "model"],
        "final_verification_hash_matches": final_verify.get("sha256") == contracts["final"]["sha256"],
        "variant_proof_rows_200": proof.get("rows") == 200,
        "variant_proof_hash_matches": proof.get("sha256") == contracts["final"]["sha256"],
    }
    remote_source_match = None
    if args.remote_notebook:
        remote_source_match = cell_sources_match(LOCAL_NOTEBOOK, args.remote_notebook.resolve())

    candidate_sha = sha256(LOCAL_NOTEBOOK)
    candidate_sha_ok = candidate_sha == "42985807e95b20d17a4d6d22acd2443dcea7e024d1994ab6983b51a210548709"
    checks = {**{f"contract_{stage}": all(v for k, v in values.items() if k != "sha256")
                 for stage, values in contracts.items()}, **member, **v1, **log_checks, **output}
    checks["local_compfix_candidate_sha_matches_audit"] = candidate_sha_ok
    if remote_source_match is not None:
        checks["remote_cell_sources_match_candidate"] = remote_source_match
    status = "PASS" if all(v is True for v in checks.values()) else "FAIL"
    result = {
        "kernel": "zhangjiaweii/ntl-r01-n08-compfix-rehearsal-200",
        "terminal_status": "COMPLETE",
        "rehearsal_scope": "200 deterministic official training texts; NO_SCORE; no accuracy was calculated.",
        "runtime_seconds": runtime,
        "checks": checks,
        "stage_artifacts": contracts,
        "comp_stack": {
            "shape": list(comp.shape),
            "dtype": str(comp.dtype),
            "sha256": sha256(required["comp_logit"]),
            "note": "This numeric output is checked for shape/finiteness only; rehearsal labels are not used for scoring.",
        },
        "v1_summary": {**v1, **v1_summary},
        "final_stage_label_change_counts": {
            "stage1_to_v1": int((frames["stage1"].model != frames["v1"].model).sum()),
            "v1_to_final": int((frames["v1"].model != frames["final"].model).sum()),
            "stage1_to_final": int((frames["stage1"].model != frames["final"].model).sum()),
        },
        "remote_candidate_cell_sources_match": remote_source_match,
        "local_candidate_notebook_sha256": candidate_sha,
        "output_log_sha256": sha256(log_path),
        "status": status,
        "overall_scope": "PASS means the rehearsal exercised the declared comp_stack, likelihood, main inference, and output gates. It remains NO_SCORE and does not prove held-out predictive quality.",
    }
    out = run_dir / "compfix-validation.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": status, "checks": checks, "comp_stack": result["comp_stack"],
                      "v1_summary": result["v1_summary"], "runtime_seconds": runtime},
                     ensure_ascii=False, indent=2))
    if status != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
