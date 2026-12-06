"""Audit whether the N10 deployment notebook differs only in dataset paths."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
RUN = ROOT / "reproduction/runs/NTL-R01/N10"
SOURCE = next((RUN / "original").glob("*.ipynb"))
DEPLOY = next((RUN / "deploy-compat").glob("*.ipynb"))
OUT = HERE / "compat-code-equivalence.json"
REPLACEMENTS = [
    ("jamesliebel", "jinghengwu"),
    ("glm53-iq3xxs-segs-a-mirror", "ntl-glm53-iq3xxs-segs-a"),
    ("glm53-iq3xxs-segs-b-mirror", "ntl-glm53-iq3xxs-segs-b"),
    ("glm53-flash-iq3xxs-segs-mirror", "ntl-flash-iq3xxs-segs"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    source = json.loads(SOURCE.read_text())
    deploy = json.loads(DEPLOY.read_text())
    a, b = source["cells"], deploy["cells"]
    if len(a) != len(b):
        raise AssertionError(f"cell count differs: {len(a)} vs {len(b)}")
    changed, residual = [], []
    for i, (cell_a, cell_b) in enumerate(zip(a, b)):
        src = "".join(cell_a.get("source", []))
        dst = "".join(cell_b.get("source", []))
        if src == dst:
            continue
        changed.append(i)
        normalized = src
        for old, new in REPLACEMENTS:
            normalized = normalized.replace(old, new)
        if normalized != dst:
            residual.append(i)
    result = {
        "source_path": str(SOURCE.relative_to(ROOT)),
        "deployment_path": str(DEPLOY.relative_to(ROOT)),
        "source_notebook_sha256": sha256(SOURCE),
        "deployment_notebook_sha256": sha256(DEPLOY),
        "source_cells": len(a),
        "deployment_cells": len(b),
        "changed_cell_indices": changed,
        "path_replacements": [{"from": x, "to": y} for x, y in REPLACEMENTS],
        "cells_differ_after_path_normalization": residual,
        "all_cells_equivalent_after_path_normalization": not residual,
        "interpretation": "The deployment notebook changes only the three GLM dataset owner/slug names in mount resolution and segment lookup; all cell source matches after those substitutions.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if residual:
        raise SystemExit("Found non-path source differences")


if __name__ == "__main__":
    main()
