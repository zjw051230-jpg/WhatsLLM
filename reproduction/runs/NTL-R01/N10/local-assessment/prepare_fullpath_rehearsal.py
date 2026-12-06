"""Build an independent N10 full-path rehearsal candidate without scoring it."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
N10 = HERE.parent
SOURCE = N10 / "deploy-compat"
DEST = N10 / "deploy-rehearsal"
NOTEBOOK_NAME = "0-689-dual-svc-residual-refinement-apex.ipynb"
CELL = 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"refusing to overwrite existing N10 candidate: {DEST}")
    shutil.copytree(SOURCE, DEST)
    src_nb_path = SOURCE / NOTEBOOK_NAME
    out_nb_path = DEST / NOTEBOOK_NAME
    src_nb = json.loads(src_nb_path.read_text())
    out_nb = json.loads(out_nb_path.read_text())
    source = "".join(src_nb["cells"][CELL]["source"])
    marker = "FAST_COMMIT = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None and len(pd.read_csv(DATA + '/test.csv')) < 50"
    if source.count(marker) != 1 or "DATA = next(" not in source:
        raise AssertionError("cell 3 no longer matches the audited FAST_COMMIT input contract")
    rehearsal = """# Private runtime rehearsal only; these training texts are not scoreable.
REHEARSAL_N = 200
if REHEARSAL_N > 0 and os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None:
    _rehearsal_data = '/kaggle/temp/ntl-n10-rehearsal-data'
    os.makedirs(_rehearsal_data, exist_ok=True)
    for _name in os.listdir(DATA):
        if _name != 'test.csv' and not os.path.exists(os.path.join(_rehearsal_data, _name)):
            os.symlink(os.path.join(DATA, _name), os.path.join(_rehearsal_data, _name))
    _rehearsal_train = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
    _rehearsal_train.sample(n=min(REHEARSAL_N, len(_rehearsal_train)), random_state=0)[['id', 'text']].to_csv(os.path.join(_rehearsal_data, 'test.csv'), index=False)
    DATA = _rehearsal_data
    print('N10 PRIVATE REHEARSAL:', REHEARSAL_N, 'training texts; NO_SCORE', flush=True)
"""
    patched = source.replace(marker, rehearsal + "\n" + marker)
    out_nb["cells"][CELL]["source"] = patched.splitlines(keepends=True)
    out_nb_path.write_text(json.dumps(out_nb, ensure_ascii=False, indent=1) + "\n")

    metadata_path = DEST / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["id"] = "zhangjiaweii/ntl-r01-n10-fullpath-rehearsal-200"
    metadata["title"] = "NTL R01 N10 Fullpath Rehearsal 200"
    metadata["is_private"] = True
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    changed_cells = []
    for idx, (a, b) in enumerate(zip(src_nb["cells"], out_nb["cells"])):
        left, right = "".join(a.get("source", [])), "".join(b.get("source", []))
        if left != right:
            changed_cells.append(idx)
            if idx != CELL or right.replace(rehearsal + "\n", "", 1) != left:
                raise AssertionError(f"unexpected change in cell {idx}")
    if changed_cells != [CELL]:
        raise AssertionError(f"unexpected changed cells: {changed_cells}")

    audit = {
        "purpose": "Private full-path runtime rehearsal; not a labeled score",
        "source_notebook_sha256": sha256(src_nb_path),
        "rehearsal_notebook_sha256": sha256(out_nb_path),
        "changed_cells": changed_cells,
        "only_source_change": "cell 3: insert deterministic 200-row training-text query source before the original FAST_COMMIT expression",
        "model_parameters_weights_and_prediction_cells_changed": False,
        "input": "200 official training texts, random_state=0; no labels are added to test.csv",
        "fast_commit": "The original <50-row condition evaluates false for the 200-row rehearsal input",
        "v1_thresholds": {"minimum_selected_texts": 50, "maximum_coverage": 0.40, "capacity_at_200_rows": 80},
        "scoring_status": "NO_SCORE; prefit assets may have seen these training rows",
        "private_kernel_slug": metadata["id"],
        "private": metadata["is_private"],
        "pushed": False,
    }
    audit_path = HERE / "fullpath-rehearsal-package-audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
