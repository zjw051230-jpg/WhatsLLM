"""Build and audit a separate private N08 full-path rehearsal package.

The only notebook source change is V1_REHEARSAL_N: 0 -> 200. This exercises
the original model path on training texts; its predictions are not scored.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
N08 = HERE.parent
SOURCE = N08 / "deploy-compat"
DEST = N08 / "deploy-rehearsal"
NOTEBOOK_NAME = "name-that-llm-sibling-odds.ipynb"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"refusing to overwrite existing rehearsal package: {DEST}")
    shutil.copytree(SOURCE, DEST)

    source_nb = json.loads((SOURCE / NOTEBOOK_NAME).read_text())
    rehearsal_nb_path = DEST / NOTEBOOK_NAME
    rehearsal_nb = json.loads(rehearsal_nb_path.read_text())
    cell = 10
    before = "".join(source_nb["cells"][cell]["source"])
    old, new = "V1_REHEARSAL_N = 0", "V1_REHEARSAL_N = 200"
    if before.count(old) != 1:
        raise AssertionError("expected a single N08 rehearsal setting in cell 10")
    if "KAGGLE_IS_COMPETITION_RERUN" not in before or "FAST_COMMIT = False" not in before:
        raise AssertionError("the source rehearsal path no longer forces full inference")
    after = before.replace(old, new)
    if "sample(n=min(V1_REHEARSAL_N, len(_tr))" not in after:
        raise AssertionError("rehearsal no longer draws only official train texts")
    rehearsal_nb["cells"][cell]["source"] = after.splitlines(keepends=True)
    rehearsal_nb_path.write_text(json.dumps(rehearsal_nb, ensure_ascii=False, indent=1) + "\n")

    metadata_path = DEST / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["id"] = "zhangjiaweii/ntl-r01-n08-fullpath-rehearsal-200"
    metadata["title"] = "NTL R01 N08 Fullpath Rehearsal 200"
    metadata["is_private"] = True
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    changed_cells = []
    for idx, (src, dst) in enumerate(zip(source_nb["cells"], rehearsal_nb["cells"])):
        a, b = "".join(src.get("source", [])), "".join(dst.get("source", []))
        if a != b:
            changed_cells.append(idx)
        if idx == cell:
            if b.replace(new, old) != a:
                raise AssertionError("cell 10 changed beyond V1_REHEARSAL_N")
        elif a != b:
            raise AssertionError(f"unexpected source change in cell {idx}")
    if changed_cells != [cell]:
        raise AssertionError(f"unexpected notebook cell differences: {changed_cells}")

    audit = {
        "purpose": "Private full-path runtime rehearsal; not a labeled score",
        "source_notebook_sha256": sha256(SOURCE / NOTEBOOK_NAME),
        "rehearsal_notebook_sha256": sha256(rehearsal_nb_path),
        "changed_cells": changed_cells,
        "only_source_change": {"cell": cell, "setting": "V1_REHEARSAL_N", "from": 0, "to": 200},
        "original_model_and_prediction_cells_unchanged": True,
        "rehearsal_input": "200 deterministic official train texts; labels are not used as queries or scoring targets",
        "fullpath_trigger": "The existing rehearsal branch sets FAST_COMMIT=False and points DATA to a temporary test.csv",
        "expected_stage2_minimum": 50,
        "v1_max_cover": 0.30,
        "expected_v1_candidate_capacity": 60,
        "scoring_status": "NO_SCORE; prefit assets may have seen these train rows",
        "private_kernel_slug": metadata["id"],
        "private": metadata["is_private"],
    }
    out = HERE / "fullpath-rehearsal-package-audit.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
