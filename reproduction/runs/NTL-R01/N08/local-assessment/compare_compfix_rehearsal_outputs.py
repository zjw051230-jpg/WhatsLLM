#!/usr/bin/env python3
"""Compare N08 baseline and compfix hard-label outputs without using truth."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
N08 = HERE.parent
DEFAULT_BASELINE = N08 / "kaggle-v1/rehearsal-v1-run-2026-12-06"
DEFAULT_COMPFIX = N08 / "kaggle-v1/live-snapshots/2026-12-06-1749"
DEFAULT_OUTPUT = HERE / "compfix-vs-baseline.json"
STAGES = {
    "stage1": "v1/stack_submission.parquet",
    "v1": "v1/v1_submission.parquet",
    "final": "submission.parquet",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def compare_stage(baseline: Path, compfix: Path) -> dict:
    old_path = baseline
    new_path = compfix
    old = pd.read_parquet(old_path)
    new = pd.read_parquet(new_path)
    old_ids = old["id"].astype(str).tolist()
    new_ids = new["id"].astype(str).tolist()
    same_ids = old_ids == new_ids
    old_labels = old["model"].astype(str).tolist()
    new_labels = new["model"].astype(str).tolist()
    transitions = Counter(
        (before, after)
        for before, after in zip(old_labels, new_labels)
        if before != after
    ) if same_ids else Counter()
    return {
        "baseline_sha256": sha256(old_path),
        "compfix_sha256": sha256(new_path),
        "baseline_rows": len(old),
        "compfix_rows": len(new),
        "columns_match_id_model": old.columns.tolist() == ["id", "model"]
        and new.columns.tolist() == ["id", "model"],
        "ids_and_order_match": same_ids,
        "hard_label_changes": sum(transitions.values()),
        "change_rate": sum(transitions.values()) / len(old) if same_ids and len(old) else None,
        "top_transitions": [
            {"from": before, "to": after, "count": count}
            for (before, after), count in transitions.most_common(20)
        ],
        "baseline_label_counts": dict(sorted(Counter(old_labels).items())),
        "compfix_label_counts": dict(sorted(Counter(new_labels).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-run", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--compfix-run", type=Path, default=DEFAULT_COMPFIX)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    baseline = args.baseline_run.resolve()
    compfix = args.compfix_run.resolve()

    stages = {
        name: compare_stage(baseline / relative, compfix / relative)
        for name, relative in STAGES.items()
    }
    checks = {
        name: values["baseline_rows"] == 200
        and values["compfix_rows"] == 200
        and values["columns_match_id_model"]
        and values["ids_and_order_match"]
        for name, values in stages.items()
    }
    result = {
        "comparison": "N08 baseline without comp_stack vs compfix with comp_stack",
        "baseline_run": str(baseline),
        "compfix_run": str(compfix),
        "truth_used": False,
        "score_computed": False,
        "interpretation": "Hard-label output comparison only; unchanged predictions do not prove equal probabilities or predictive quality.",
        "checks": checks,
        "stages": stages,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({
        "status": result["status"],
        "truth_used": False,
        "stages": {
            name: {
                "same_ids_and_order": data["ids_and_order_match"],
                "hard_label_changes": data["hard_label_changes"],
                "change_rate": data["change_rate"],
            }
            for name, data in stages.items()
        },
        "output": str(args.output),
    }, ensure_ascii=False, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
