"""Build N07 full-path rehearsal with the audited path-root compatibility fix."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
N07 = HERE.parent
ORIGINAL = N07 / "original"
SOURCE = N07 / "deploy-pathfix"
DEST = N07 / "deploy-rehearsal"
NOTEBOOK_NAME = "0-689-real-glm-5-3-likelihood-on-2xt4.ipynb"
REHEARSAL_CELL = 10


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"refusing to overwrite N07 rehearsal package: {DEST}")
    original_nb = json.loads(next(ORIGINAL.glob("*.ipynb")).read_text())
    source_path = SOURCE / NOTEBOOK_NAME
    source_nb = json.loads(source_path.read_text())
    target_nb = copy.deepcopy(source_nb)
    dry_run = json.loads((N07 / "kaggle-v1/path-only-patch-dry-run.json").read_text())
    roots: dict[str, str] = dry_run["dataset_path_roots"]

    source_cell = "".join(source_nb["cells"][REHEARSAL_CELL]["source"])
    old, new = "V1_REHEARSAL_N = 0", "V1_REHEARSAL_N = 200"
    if source_cell.count(old) != 1 or "V1_REHEARSAL = V1_REHEARSAL_N > 0 and not V1_RERUN" not in source_cell:
        raise AssertionError("N07 full-path rehearsal hook changed")
    target_nb["cells"][REHEARSAL_CELL]["source"] = source_cell.replace(old, new).splitlines(keepends=True)

    changed_cells = []
    for idx, (original, target) in enumerate(zip(original_nb["cells"], target_nb["cells"])):
        before = "".join(original.get("source", []))
        after = "".join(target.get("source", []))
        if idx == REHEARSAL_CELL:
            after = after.replace(new, old, 1)
        for flat, namespaced in sorted(roots.items(), key=lambda pair: len(pair[0]), reverse=True):
            after = after.replace(namespaced, flat)
        if before != after:
            raise AssertionError(f"normalizing path and rehearsal edits does not recover original cell {idx}")
        final_source = "".join(target_nb["cells"][idx].get("source", []))
        if before != final_source:
            changed_cells.append(idx)
    if changed_cells != [8, 10, 13, 53, 54, 59]:
        raise AssertionError(f"unexpected changed cells: {changed_cells}")

    shutil.copytree(SOURCE, DEST)
    target_path = DEST / NOTEBOOK_NAME
    target_path.write_text(json.dumps(target_nb, ensure_ascii=False, indent=1) + "\n")
    metadata_path = DEST / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["id"] = "zhangjiaweii/ntl-r01-n07-fullpath-rehearsal-200"
    metadata["title"] = "NTL R01 N07 Fullpath Rehearsal 200"
    metadata["is_private"] = True
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    audit = {
        "purpose": "Private full S10 + GLM V1 runtime rehearsal; not a labeled score",
        "source_pathfix_sha256": sha256(source_path),
        "rehearsal_notebook_sha256": sha256(target_path),
        "changed_cells": changed_cells,
        "path_fix": "flat Dataset roots -> /kaggle/input/datasets/<owner>/<slug>",
        "rehearsal": {"cell": REHEARSAL_CELL, "setting": "V1_REHEARSAL_N", "from": 0, "to": 200},
        "after_reversing_path_and_rehearsal_edits_matches_original": True,
        "model_parameters_weights_and_prediction_logic_changed": False,
        "v1_thresholds": {"minimum_selected_texts": 50, "maximum_coverage": 0.30, "capacity_at_200_rows": 60},
        "scoring_status": "NO_SCORE; queries are sampled from official train and prefitted assets may have seen them",
        "private_kernel_slug": metadata["id"],
        "private": metadata["is_private"],
        "pushed": False,
    }
    (HERE / "fullpath-rehearsal-package-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
