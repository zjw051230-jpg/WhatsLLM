#!/usr/bin/env python3
"""Check whether N08 reuses N03's Residual component and link its OOF evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
N03_NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N03/deploy/0-730-the-model-lineup.ipynb"
N08_NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N08/original/name-that-llm-sibling-odds.ipynb"
N03_OOF = ROOT / "reproduction/runs/NTL-R01/N03/local-assessment/svc_residual_group_cv_metrics_sklearn161.json"
OUT = HERE / "residual_source_identity.json"
EXPECTED_N03_CELL = "6c31639eea341d67debe71e5b9a5eed0bc2d5568edcb6bcf2001946d07640fb4"
EXPECTED_N08_CELL = "abd84557edf5c06d03fce3eab08c2f164a62352d58948aa6409a97302048fb46"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def residual_source(path: Path) -> tuple[int, str]:
    notebook = json.loads(path.read_text())
    for index, cell in enumerate(notebook["cells"]):
        source = "".join(cell.get("source", []))
        if "class Residual" in source and "def predict_log_probability" in source:
            return index, source
    raise RuntimeError(f"Residual class not found in {path}")


n03_cell, n03_source = residual_source(N03_NOTEBOOK)
n08_cell, n08_source = residual_source(N08_NOTEBOOK)
n03_hash = sha256_text(n03_source)
n08_hash = sha256_text(n08_source)
assert n03_hash == EXPECTED_N03_CELL
assert n08_hash == EXPECTED_N08_CELL
assert n03_source.rstrip() == n08_source.rstrip()

metrics = json.loads(N03_OOF.read_text())
result = {
    "experiment": "N08/N03 Residual source identity and linked prompt-group OOF evidence",
    "source_identity": {
        "N03_notebook": str(N03_NOTEBOOK.relative_to(ROOT)),
        "N03_cell": n03_cell,
        "N03_cell_sha256": n03_hash,
        "N08_notebook": str(N08_NOTEBOOK.relative_to(ROOT)),
        "N08_cell": n08_cell,
        "N08_cell_sha256": n08_hash,
        "identical_after_trailing_whitespace_trim": True,
        "only_difference": "N03 source has one extra final newline",
    },
    "linked_N03_OOF_evidence": {
        "metrics_file": str(N03_OOF.relative_to(ROOT)),
        "environment": metrics["environment"],
        "summary": metrics["summary"],
        "scope": metrics.get("scope_note"),
    },
    "interpretation": (
        "The N03 OOF experiment supplies local component evidence for the same Residual class used by N08, "
        "when applied to the N03 experiment's weak FAST_COMMIT SVC logits. It does not evaluate N08's S10 ensemble, "
        "V1 GLM prefix decisions, full Stage 3 output, or Kaggle score."
    ),
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result, ensure_ascii=False, indent=2))
