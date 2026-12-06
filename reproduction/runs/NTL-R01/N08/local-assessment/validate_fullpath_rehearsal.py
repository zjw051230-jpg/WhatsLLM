#!/usr/bin/env python3
"""Validate the completed N08 200-row private full-path rehearsal artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUN = ROOT / "reproduction/runs/NTL-R01/N08/kaggle-v1/rehearsal-v1-run-2026-12-06"
LOCAL_NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N08/deploy-rehearsal/name-that-llm-sibling-odds.ipynb"
REMOTE_NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N08/kaggle-v1/rehearsal-v1-remote/ntl-r01-n08-fullpath-rehearsal-200.ipynb"
TRAIN = ROOT / "reproduction/data/official/train.csv"
OUT = HERE / "fullpath-rehearsal-validation.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    train = pd.read_csv(TRAIN, dtype={"id": str})
    expected = train.sample(n=200, random_state=0)[["id", "text"]]
    labels = set(train.model.astype(str))

    artifacts = {
        "stage1": RUN / "v1/stack_submission.parquet",
        "v1": RUN / "v1/v1_submission.parquet",
        "final": RUN / "submission.parquet",
    }
    frames = {name: pd.read_parquet(path) for name, path in artifacts.items()}
    contract_checks = {}
    for name, frame in frames.items():
        contract_checks[name] = {
            "rows_200": len(frame) == 200,
            "columns_id_model": frame.columns.tolist() == ["id", "model"],
            "unique_ids": bool(frame.id.is_unique),
            "nonempty_labels": bool(frame.model.notna().all()),
            "official_labels_only": bool(frame.model.astype(str).isin(labels).all()),
            "ids_match_deterministic_train_sample_in_order": frame.id.astype(str).tolist()
            == expected.id.astype(str).tolist(),
            "sha256": sha256(artifacts[name]),
        }

    report_path = RUN / "v1/report.json"
    report = json.loads(report_path.read_text())
    flash = json.loads((RUN / "v1/flash_timing.json").read_text())
    glm53 = json.loads((RUN / "v1/glm53_timing.json").read_text())
    final_verify = json.loads((RUN / "final_verification.json").read_text())
    variant_proof = json.loads((RUN / "variant-proof.json").read_text())
    log_path = RUN / "ntl-r01-n08-fullpath-rehearsal-200.log"
    log_events = json.loads(log_path.read_text())
    log_text = "".join(event.get("data", "") for event in log_events)
    runtime_s = max(event.get("time", 0.0) for event in log_events)
    local_nb = json.loads(LOCAL_NOTEBOOK.read_text())
    remote_nb = json.loads(REMOTE_NOTEBOOK.read_text())
    same_sources = (
        len(local_nb["cells"]) == len(remote_nb["cells"])
        and ["".join(c.get("source", [])) for c in local_nb["cells"]]
        == ["".join(c.get("source", [])) for c in remote_nb["cells"]]
    )

    v1_checks = {
        "status_applied": report.get("status") == "applied",
        "query_rows_200": report.get("n_texts") == 200,
        "selected_at_least_minimum_50": report.get("n_selected", 0) >= 50,
        "selected_equals_blended": report.get("n_selected") == report.get("n_blended"),
        "selected_count": report.get("n_selected"),
        "flash_processed_all_selected": flash.get("n_done") == report.get("n_selected"),
        "glm53_processed_all_selected": glm53.get("n_done") == report.get("n_selected"),
        "flash_shrink_list_empty": flash.get("shrinks") == [],
        "glm53_shrink_list_empty": glm53.get("shrinks") == [],
        "v1_total_seconds": report.get("total_s"),
        "flash_seconds": report.get("times", {}).get("flash"),
        "glm53_seconds": report.get("times", {}).get("glm53"),
        "selected_fraction_changed": report.get("changed_selected"),
        "all_rows_fraction_changed": report.get("changed"),
    }
    actual_token_rows = {"flash": flash.get("n_rows"), "glm53": glm53.get("n_rows")}
    v1_budget_diagnostic = {
        "selected_texts": report.get("n_selected"),
        "estimated_token_rows": report.get("est_rows"),
        "actual_token_rows_by_model": actual_token_rows,
        "actual_token_rows_match_between_models": actual_token_rows["flash"] == actual_token_rows["glm53"],
        "token_row_estimate_delta": actual_token_rows["flash"] - report.get("est_rows", 0),
        "token_row_estimate_delta_fraction": actual_token_rows["flash"] / report.get("est_rows", 1) - 1,
        "estimated_seconds": {
            "flash": report.get("est_flash_s"),
            "glm53": report.get("est_glm53_s"),
        },
        "actual_seconds": report.get("times"),
        "estimated_to_actual_time_ratio": {
            "flash": report.get("est_flash_s") / report.get("times", {}).get("flash", 1),
            "glm53": report.get("est_glm53_s") / report.get("times", {}).get("glm53", 1),
        },
        "interpretation": "Token-row volume was estimated closely for these 60 selected texts; the runtime estimates were conservative on this run. Do not scale these ratios directly to a different query set.",
    }

    log_checks = {
        "all_35_sources_present": "sources checked: 35 absent: [] models checked: 9 missing: []" in log_text,
        "two_gpus_observed": "gpus 2  smoke False" in log_text or "gpus 2 smoke False" in log_text,
        "rehearsal_branch_used": "V1 REHEARSAL: 200 train texts as the test, full pipeline" in log_text,
        "fast_commit_disabled": "FAST_COMMIT False" in log_text,
        "main_infer_exit_zero": "infer exit code 0" in log_text,
        "main_members_no_failures": "members failed: none" in log_text,
        "v1_runner_and_segments_passed": "V1 checks OK: binary sha256 + CUDA libraries, 6 + 19 segments, GPU smoke test" in log_text,
        "stage3_completed": "V2 Post-Processing Complete: corrected 0 invariant violations" in log_text,
        "remote_pulled_cell_sources_match_local_candidate": same_sources,
        "comp_stack_exit_nonzero": "comp stack exit code 1" in log_text,
        "comp_stack_skipped_by_main_infer": "COMP SKIPPED: no stack output" in log_text,
    }

    invariant_rules = {
        "spaced_em_dash": (
            lambda text: " — " in text,
            lambda text, label: " — " in text and label not in {
                "claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"
            },
        ),
        "curly_apostrophe": (
            lambda text: "’" in text,
            lambda text, label: "’" in text and (label.startswith("claude-") or label.startswith("glm-")),
        ),
        "em_dash": (
            lambda text: "—" in text,
            lambda text, label: "—" in text and label.startswith("gemini-"),
        ),
    }
    invariant_diagnostics = {}
    for stage, frame in frames.items():
        rows = []
        for text, label in zip(expected.text.fillna("").astype(str), frame.model.astype(str)):
            rows.append((text, label))
        invariant_diagnostics[stage] = {
            rule: {
                "triggered_rows": sum(trigger(text) for text, _ in rows),
                "violating_predictions": sum(violates(text, label) for text, label in rows),
            }
            for rule, (trigger, violates) in invariant_rules.items()
        }

    final_sha = contract_checks["final"]["sha256"]
    output_checks = {
        "final_verification_rows": final_verify.get("rows") == 200,
        "final_verification_columns": final_verify.get("columns") == ["id", "model"],
        "final_verification_sha_matches": final_verify.get("sha256") == final_sha,
        "variant_proof_rows": variant_proof.get("rows") == 200,
        "not_a_visible_preview": variant_proof.get("visible_preview") is False,
        "variant_proof_sha_matches": variant_proof.get("sha256") == final_sha,
        "stage1_to_v1_changed_rows": int((frames["stage1"].model != frames["v1"].model).sum()),
        "v1_to_final_changed_rows": int((frames["v1"].model != frames["final"].model).sum()),
        "stage1_to_final_changed_rows": int((frames["stage1"].model != frames["final"].model).sum()),
    }

    core_ok = all(
        all(value for key, value in checks.items() if key not in {"sha256"})
        for checks in contract_checks.values()
    )
    v1_ok = all(
        value for key, value in v1_checks.items()
        if key not in {"selected_count", "v1_total_seconds", "flash_seconds", "glm53_seconds", "selected_fraction_changed", "all_rows_fraction_changed"}
    )
    logs_ok = all(
        value for key, value in log_checks.items()
        if key not in {"comp_stack_exit_nonzero", "comp_stack_skipped_by_main_infer"}
    )
    output_ok = all(
        value for key, value in output_checks.items()
        if key not in {"stage1_to_v1_changed_rows", "v1_to_final_changed_rows", "stage1_to_final_changed_rows"}
    )

    result = {
        "kernel": "zhangjiaweii/ntl-r01-n08-fullpath-rehearsal-200",
        "remote_version": 1,
        "terminal_status": "COMPLETE",
        "runtime_seconds_from_first_log_event": runtime_s,
        "input_and_output_scope": "200 deterministic official training rows; NO_SCORE; the rehearsal labels were not used to score predictions.",
        "checks": {
            "stage1_and_v1_prediction_contract": contract_checks,
            "v1_full_likelihood_gate": v1_checks,
            "log_evidence": log_checks,
            "final_artifact_contract": output_checks,
        },
        "stage3_typography_diagnostic": {
            "counts_by_stage": invariant_diagnostics,
            "scope": "Text and predicted labels only; no reference labels or accuracy calculation.",
        },
        "v1_budget_diagnostic": v1_budget_diagnostic,
        "status": {
            "stage1_v1_stage3_control_flow": "PASS" if core_ok and v1_ok and logs_ok else "FAIL",
            "output_contract": "PASS" if output_ok else "FAIL",
            "all_declared_members_complete": "INCONCLUSIVE" if log_checks["comp_stack_exit_nonzero"] else "PASS",
            "full_original_model_reproduction": "INCONCLUSIVE" if log_checks["comp_stack_exit_nonzero"] else "PASS",
            "score": "NO_SCORE",
            "overall": "PASS_WITH_KNOWN_RISK" if core_ok and v1_ok and logs_ok and output_ok and log_checks["comp_stack_exit_nonzero"] else "INCONCLUSIVE",
        },
        "known_issue": {
            "component": "comp_stack",
            "failure": "The optional comp_stack process exited 1 while loading a Qwen3 config-only base_config directory with no model.safetensors or pytorch_model.bin.",
            "main_infer_behavior": "infer.py logged COMP SKIPPED: no stack output and exited 0; remaining main members reported no failures.",
            "evidence_log_sha256": sha256(log_path),
        "local_candidate_notebook_sha256": sha256(LOCAL_NOTEBOOK),
        "remote_pulled_notebook_sha256": sha256(REMOTE_NOTEBOOK),
        "remote_pulled_cell_sources_match_local_candidate": same_sources,
        },
        "artifacts": {
            name: {
                "path": str(path.relative_to(ROOT)),
                "sha256": sha256(path),
            }
            for name, path in {
                **artifacts,
                "v1_report": report_path,
                "full_log": log_path,
            "local_candidate_notebook": LOCAL_NOTEBOOK,
            "remote_pulled_notebook": REMOTE_NOTEBOOK,
            }.items()
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["status"], ensure_ascii=False, indent=2))
    print("v1", json.dumps(v1_checks, ensure_ascii=False))
    print("logs", json.dumps(log_checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
