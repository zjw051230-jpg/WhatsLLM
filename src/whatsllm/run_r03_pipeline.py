"""Run the deterministic R03 split, Dev EDA, stress suite, and M1 audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .audit_public_data import audit_public_data
from .dev_eda import run_dev_eda
from .schema import CANONICAL_LABELS
from .split import PROJECT_ROOT, sha256_file, verify_split_reproducibility, write_split_artifacts
from .stress import (
    generate_incomplete_group_scenarios,
    generate_length_and_composite_shift_scenarios,
    generate_prior_shift_scenarios,
    run_negative_failure_injection_suite,
)
from .lockbox import load_dev_only


TRAIN_CSV = PROJECT_ROOT / "reproduction/data/official/train.csv"
ARTIFACT_DIR = PROJECT_ROOT / "research/NTL-R03/artifacts"
SPLIT_CSV = ARTIFACT_DIR / "split_assignments.csv"
STRESS_SUMMARY = ARTIFACT_DIR / "stress_suite_summary.json"
RUN_SUMMARY = ARTIFACT_DIR / "r03_run_summary.json"
QUARANTINE_INDEX = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts/quarantine_index.json"
ACCESS_LOG = PROJECT_ROOT / ".anti-codex-state/r03_local_artifacts/lockbox_access_log.jsonl"


def _sha256_canonical(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _write_stress_summary(dev_meta: Any) -> dict[str, Any]:
    prior = generate_prior_shift_scenarios(dev_meta)
    inference, audit_meta = generate_incomplete_group_scenarios(dev_meta)
    length = generate_length_and_composite_shift_scenarios(dev_meta)
    failure_suite = run_negative_failure_injection_suite()
    singleton_count = int(inference["row_local_fallback_required"].sum())
    summary = {
        "suite_version": "NTL-R03-DEV-STRESS-FIXTURES-V1",
        "seed": 20261207,
        "fixture_sources": "Dev-only metadata plus pure synthetic 18-class contract fixtures.",
        "prior_shift_scenarios": prior,
        "incomplete_group_scenarios": {
            "cluster_sizes": [1, 2, 4, 8],
            "inference_rows": int(len(inference)),
            "audit_rows": int(len(audit_meta)),
            "inference_contains_prompt_id": "prompt_id" in inference.columns,
            "singleton_rows": singleton_count,
            "singleton_rows_require_row_local_fallback": bool(
                inference.loc[inference["row_local_fallback_required"], "row_local_fallback_required"].all()
            ),
            "scenario_row_counts": {
                str(key): int(value)
                for key, value in inference["scenario_id"].value_counts().sort_index().items()
            },
        },
        "length_and_composite_shift_scenarios": length,
        "negative_failure_injection_suite": failure_suite,
        "scope": "No model training, no fitted clustering, and no model scores are produced.",
    }
    STRESS_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    STRESS_SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def run_pipeline() -> dict[str, Any]:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    split_manifest = write_split_artifacts(TRAIN_CSV, artifact_dir=ARTIFACT_DIR)
    reproducibility = verify_split_reproducibility(TRAIN_CSV)
    eda = run_dev_eda(
        TRAIN_CSV,
        SPLIT_CSV,
        split_manifest_path=ARTIFACT_DIR / "split_manifest.json",
        artifact_dir=ARTIFACT_DIR,
        access_log_path=ACCESS_LOG,
    )
    dev_meta = load_dev_only(TRAIN_CSV, SPLIT_CSV, access_log_path=ACCESS_LOG)
    stress = _write_stress_summary(dev_meta)
    audit = audit_public_data(
        TRAIN_CSV,
        SPLIT_CSV,
        artifact_dir=ARTIFACT_DIR,
        quarantine_index_path=QUARANTINE_INDEX,
    )

    artifact_paths = [
        ARTIFACT_DIR / "split_assignments.csv",
        ARTIFACT_DIR / "split_manifest.json",
        ARTIFACT_DIR / "dev_eda_summary.json",
        ARTIFACT_DIR / "dev_eda_per_class.csv",
        STRESS_SUMMARY,
        ARTIFACT_DIR / "public_data_admission_manifest.json",
        ARTIFACT_DIR / "public_data_sources.csv",
        ARTIFACT_DIR / "cross_source_overlap_matrix.csv",
        QUARANTINE_INDEX,
    ]
    artifact_hashes = {
        str(path.relative_to(PROJECT_ROOT)): sha256_file(path) for path in artifact_paths
    }
    summary = {
        "pipeline_version": "NTL-R03-M0-M1-V1",
        "status": "COMPLETE_NO_TRAINING_NO_SCORING_NO_NETWORK",
        "official_train_path": TRAIN_CSV.relative_to(PROJECT_ROOT).as_posix(),
        "official_train_sha256": split_manifest["input_sha256"],
        "canonical_labels": list(CANONICAL_LABELS),
        "split": {
            "canonical_split_sha256": split_manifest["canonical_split_sha256"],
            "manifest_canonical_sha256": split_manifest["manifest_canonical_sha256"],
            "total_rows": split_manifest["total_rows"],
            "dev_rows": split_manifest["dev_rows"],
            "dev_prompts": split_manifest["dev_prompts"],
            "lockbox_rows": split_manifest["lockbox_rows"],
            "lockbox_prompts": split_manifest["lockbox_prompts"],
            "reproducibility_check": reproducibility,
        },
        "dev_eda": {
            "rows": eda["dev_rows"],
            "prompts": eda["dev_prompts"],
            "lockbox_rows_summarized": 0,
        },
        "stress_suite": {
            "negative_checks": stress["negative_failure_injection_suite"]["n_checks"],
            "negative_checks_passed": stress["negative_failure_injection_suite"]["n_passed"],
            "inference_rows": stress["incomplete_group_scenarios"]["inference_rows"],
        },
        "m1_public_data_audit": {
            "source_units": audit["source_unit_count"],
            "admitted_source_units": audit["admitted_source_units"],
            "gate_rows_screened": audit["official_overlap_gate"]["rows_screened"],
            "gate_rows_quarantined": audit["official_overlap_gate"]["rows_quarantined_after_component_propagation"],
            "direct_official_hits": audit["taint_propagation"]["direct_official_hit_rows"],
            "component_propagated_official_rows": audit["taint_propagation"]["component_propagated_official_quarantine_rows"],
            "direct_benchmark_exclusions": audit["taint_propagation"]["direct_benchmark_exclusion_rows"],
            "component_propagated_benchmark_taint_rows": audit["taint_propagation"]["component_or_normalized_propagated_benchmark_taint_rows"],
            "unquarantined_linked_official_rows": audit["taint_propagation"]["unquarantined_linked_official_rows"],
            "unquarantined_benchmark_copies": audit["taint_propagation"]["unquarantined_benchmark_copies"],
        },
        "artifact_sha256": artifact_hashes,
        "canonical_run_summary_sha256": _sha256_canonical(
            {
                "artifact_sha256": artifact_hashes,
                "canonical_split_sha256": split_manifest["canonical_split_sha256"],
                "manifest_canonical_sha256": split_manifest["manifest_canonical_sha256"],
            }
        ),
    }
    RUN_SUMMARY.write_text(
        json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    print(json.dumps(run_pipeline(), ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
