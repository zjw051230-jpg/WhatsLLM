"""Build a private N02 full-path rehearsal from the existing deployment copy."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


HERE = Path(__file__).resolve().parent
N02 = HERE.parent
SOURCE = N02 / "deploy"
DEST = N02 / "deploy-rehearsal"
NOTEBOOK_NAME = "0-730-residual-sibling-gating-pb115-hybrid.ipynb"
CELL = 3


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"refusing to overwrite N02 rehearsal package: {DEST}")
    source_path = SOURCE / NOTEBOOK_NAME
    source_nb = json.loads(source_path.read_text())
    target_nb = json.loads(source_path.read_text())
    source = "".join(source_nb["cells"][CELL]["source"])
    marker = "FAST_COMMIT = os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None and len(pd.read_csv(DATA + '/test.csv')) < 50"
    if source.count(marker) != 1:
        raise AssertionError("N02 FAST_COMMIT input gate changed")
    rehearsal = """# Private runtime rehearsal only; do not score train-overlap predictions.
REHEARSAL_N = 200
if REHEARSAL_N > 0 and os.getenv('KAGGLE_IS_COMPETITION_RERUN') is None:
    _rehearsal_data = '/kaggle/temp/ntl-n02-rehearsal-data'
    os.makedirs(_rehearsal_data, exist_ok=True)
    for _name in os.listdir(DATA):
        if _name != 'test.csv' and not os.path.exists(os.path.join(_rehearsal_data, _name)):
            os.symlink(os.path.join(DATA, _name), os.path.join(_rehearsal_data, _name))
    _rehearsal_train = pd.read_csv(os.path.join(DATA, 'train.csv'), dtype={'id': str})
    _rehearsal_train.sample(n=min(REHEARSAL_N, len(_rehearsal_train)), random_state=0)[['id', 'text']].to_csv(os.path.join(_rehearsal_data, 'test.csv'), index=False)
    DATA = _rehearsal_data
    print('N02 PRIVATE REHEARSAL:', REHEARSAL_N, 'training texts; NO_SCORE', flush=True)
"""
    patched = source.replace(marker, rehearsal + "\n" + marker)
    target_nb["cells"][CELL]["source"] = patched.splitlines(keepends=True)
    changed = [i for i,(a,b) in enumerate(zip(source_nb["cells"],target_nb["cells"])) if a.get("source")!=b.get("source")]
    if changed != [CELL] or patched.replace(rehearsal + "\n", "", 1) != source:
        raise AssertionError(f"unexpected source diff: {changed}")

    max_cover_line = "'--max-cover', '0.40'"
    if max_cover_line not in "".join(source_nb["cells"][34]["source"]):
        raise AssertionError("N02 V1 max-cover no longer equals 0.40")
    v1 = "".join(source_nb["cells"][31]["source"])
    if "default=50" not in v1:
        raise AssertionError("N02 V1 minimum-text threshold no longer equals 50")

    shutil.copytree(SOURCE, DEST)
    out_path = DEST / NOTEBOOK_NAME
    out_path.write_text(json.dumps(target_nb, ensure_ascii=False, indent=1) + "\n")
    metadata_path = DEST / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["id"] = "zhangjiaweii/ntl-r01-n02-fullpath-rehearsal-200"
    metadata["title"] = "NTL R01 N02 Fullpath Rehearsal 200"
    metadata["is_private"] = True
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")

    audit = {
        "purpose": "Private Stage1 + PB115 GLM + Stage3 runtime rehearsal; not a score",
        "source_notebook_sha256": sha256(source_path),
        "rehearsal_notebook_sha256": sha256(out_path),
        "changed_cells": changed,
        "only_source_change": "cell 3 inserts a deterministic 200-row train-text query before the original FAST_COMMIT gate",
        "model_weights_parameters_and_prediction_logic_changed": False,
        "input": "200 official training texts; no labels in test.csv",
        "v1_thresholds": {"minimum_selected_texts": 50, "max_cover": 0.40, "capacity_at_200": 80},
        "scoring_status": "NO_SCORE; prefit assets may have seen train rows",
        "private_kernel_slug": metadata["id"],
        "private": metadata["is_private"],
        "pushed": False,
    }
    (HERE / "fullpath-rehearsal-package-audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
