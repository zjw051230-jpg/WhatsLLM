"""Build a private N07 deployment copy with path-root compatibility only."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
N07 = HERE.parent
SOURCE = N07 / "deploy-compat"
ORIGINAL = N07 / "original"
DEST = N07 / "deploy-pathfix"
NOTEBOOK_NAME = "0-689-real-glm-5-3-likelihood-on-2xt4.ipynb"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"refusing to overwrite existing path-fix package: {DEST}")
    dry_run = json.loads((N07 / "kaggle-v1/path-only-patch-dry-run.json").read_text())
    path_roots: dict[str, str] = dry_run["dataset_path_roots"]
    if not dry_run["all_changed_cells_equal_original_after_proposed_path_rewrite"]:
        raise AssertionError("path-only audit did not prove normalized equivalence")
    replacements = sorted(path_roots.items(), key=lambda pair: len(pair[0]), reverse=True)

    shutil.copytree(SOURCE, DEST)
    original_nb = json.loads((ORIGINAL / NOTEBOOK_NAME).read_text())
    source_nb = json.loads((SOURCE / NOTEBOOK_NAME).read_text())
    target_path = DEST / NOTEBOOK_NAME
    target_nb = json.loads(target_path.read_text())
    if len(original_nb["cells"]) != len(source_nb["cells"]) or len(source_nb["cells"]) != len(target_nb["cells"]):
        raise AssertionError("Notebook cell count changed")

    changed_cells = []
    replacement_counts = {old: 0 for old, _ in replacements}
    for idx, (original_cell, source_cell, target_cell) in enumerate(
        zip(original_nb["cells"], source_nb["cells"], target_nb["cells"])
    ):
        original_code = "".join(original_cell.get("source", []))
        deploy_code = "".join(source_cell.get("source", []))
        code = "".join(target_cell.get("source", []))
        for old, new in replacements:
            n = code.count(old)
            replacement_counts[old] += n
            code = code.replace(old, new)
        reversed_code = code
        for old, new in replacements:
            reversed_code = reversed_code.replace(new, old)
        if reversed_code != original_code:
            raise AssertionError(f"path-root patch does not reverse to original cell {idx}")
        if code != deploy_code:
            changed_cells.append(idx)
            target_cell["source"] = code.splitlines(keepends=True)

    if changed_cells != [8, 13, 53, 54, 59]:
        raise AssertionError(f"unexpected changed cells: {changed_cells}")
    target_path.write_text(json.dumps(target_nb, ensure_ascii=False, indent=1) + "\n")

    metadata_path = DEST / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["id"] = "zhangjiaweii/ntl-r01-n07-path-fix"
    metadata["title"] = "NTL R01 N07 Path Fix"
    metadata["is_private"] = True
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    audit = {
        "purpose": "Private retry of the input-path preflight using current namespaced Dataset mounts",
        "failed_v1": "zhangjiaweii/ntl-r01-n07-compat",
        "source_deploy_sha256": sha256(SOURCE / NOTEBOOK_NAME),
        "pathfix_notebook_sha256": sha256(target_path),
        "changed_cells": changed_cells,
        "path_root_mapping": path_roots,
        "replacement_counts": replacement_counts,
        "after_reverse_normalization_matches_original_cells": changed_cells,
        "model_parameters_weights_prediction_logic_changed": False,
        "source_dataset_manifests_cover_all_82_failed_preflight_paths": True,
        "limitations": [
            "Current manifests may differ from the exact v1 attachment snapshot.",
            "Passing preflight does not prove full inference or score.",
            "This candidate has not been pushed or run.",
        ],
        "private_kernel_slug": metadata["id"],
    }
    out = HERE / "pathfix-package-audit.json"
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in audit.items() if k != "path_root_mapping"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
