"""Build N03's private full inference rehearsal without changing its model path."""
from __future__ import annotations

import copy
import hashlib
import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
N03 = HERE.parent
SOURCE = N03 / "deploy"
DEST = N03 / "deploy-rehearsal"
NOTEBOOK_NAME = "0-730-the-model-lineup.ipynb"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"refusing to overwrite N03 rehearsal package: {DEST}")
    source_path = SOURCE / NOTEBOOK_NAME
    source_nb = json.loads(source_path.read_text())
    target_nb = copy.deepcopy(source_nb)

    cell2 = "".join(source_nb["cells"][2]["source"])
    gate = "FAST_COMMIT = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None and len(pd.read_csv(V1_TEST_CSV)) < 50"
    forced = "FAST_COMMIT = False  # private full-path rehearsal only"
    if cell2.count(gate) != 1:
        raise AssertionError("N03 FAST_COMMIT gate changed")
    target_nb["cells"][2]["source"] = cell2.replace(gate, forced).splitlines(keepends=True)

    cell6 = "".join(source_nb["cells"][6]["source"])
    old, new = "V1_REHEARSAL_N = 0", "V1_REHEARSAL_N = 200"
    if cell6.count(old) != 1 or "if not FAST_COMMIT:" not in cell6:
        raise AssertionError("N03 V1 rehearsal hook changed")
    target_nb["cells"][6]["source"] = cell6.replace(old, new).splitlines(keepends=True)

    changed = [i for i,(a,b) in enumerate(zip(source_nb["cells"],target_nb["cells"])) if a.get("source")!=b.get("source")]
    if changed != [2,6]:
        raise AssertionError(f"unexpected changed cells: {changed}")
    normalized2 = "".join(target_nb["cells"][2]["source"]).replace(forced, gate, 1)
    normalized6 = "".join(target_nb["cells"][6]["source"]).replace(new, old, 1)
    if normalized2 != cell2 or normalized6 != cell6:
        raise AssertionError("normalizing the two rehearsal-only edits does not recover the source")

    v1src = next("".join(c.get("source",[])) for c in source_nb["cells"] if "--max-cover" in "".join(c.get("source",[])) and "--min-texts" in "".join(c.get("source",[])))
    if "default=50" not in v1src:
        raise AssertionError("could not confirm the V1 50-row minimum")
    max_cover = 0.40
    if "'--max-cover', '0.40'" not in "".join(source_nb["cells"][28]["source"]):
        raise AssertionError("N03 V1 command max-cover differs from the audited 0.40 value")

    shutil.copytree(SOURCE, DEST)
    target_path = DEST / NOTEBOOK_NAME
    target_path.write_text(json.dumps(target_nb, ensure_ascii=False, indent=1) + "\n")
    metadata_path = DEST / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["id"] = "zhangjiaweii/ntl-r01-n03-fullpath-rehearsal-200"
    metadata["title"] = "NTL R01 N03 Fullpath Rehearsal 200"
    metadata["is_private"] = True
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    audit = {
        "purpose": "Private Stage1 + PB115 GLM + Stage3 runtime rehearsal; no score",
        "source_notebook_sha256": sha256(source_path),
        "rehearsal_notebook_sha256": sha256(target_path),
        "changed_cells": changed,
        "cell2_change": "force FAST_COMMIT=False so the guarded full path is entered",
        "cell6_change": "V1_REHEARSAL_N 0 -> 200; the existing hook supplies deterministic official training texts",
        "normalized_cells_recover_original_source": True,
        "model_weights_parameters_and_prediction_logic_changed": False,
        "v1_thresholds": {"minimum_selected_texts": 50, "max_cover": max_cover, "candidate_capacity_at_200": 80},
        "scoring_status": "NO_SCORE; rehearsal queries are official training texts and prefitted assets may have seen them",
        "private_kernel_slug": metadata["id"],
        "private": metadata["is_private"],
        "pushed": False,
    }
    (HERE / "fullpath-rehearsal-package-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
