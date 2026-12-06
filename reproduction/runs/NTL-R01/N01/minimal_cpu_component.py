#!/usr/bin/env python3
"""Run N01's exact FAST_COMMIT CPU baseline cell on the public local sample."""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "reproduction/data/official"
NOTEBOOK = next((RUN_DIR / "source/latest").glob("*.ipynb"))
EXPECTED_NOTEBOOK_SHA256 = "79bd0c330450898b6b3d131ef4435946ca4566ecd282069fd3595196593e4999"
ARTIFACT = RUN_DIR / "local-fast-path.parquet"
RESULT = RUN_DIR / "minimal-cpu-check.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


notebook_sha = sha256(NOTEBOOK)
assert notebook_sha == EXPECTED_NOTEBOOK_SHA256, "N01 source/latest changed; review the selected cell before running"
nb = json.loads(NOTEBOOK.read_text())
cell_index = 34
cell_source = "".join(nb["cells"][cell_index]["source"])
assert "TfidfVectorizer(analyzer='char'" in cell_source
assert "LinearSVC(C=1,random_state=113)" in cell_source

# The current public test file has three rows and no scoring-rerun variable, so this
# is the exact visible-preview branch condition used by the notebook.
import pandas as pd

test_path = DATA_DIR / "test.csv"
test_rows = len(pd.read_csv(test_path))
assert os.getenv("KAGGLE_IS_COMPETITION_RERUN") is None and test_rows < 50

namespace = {
    "FAST_COMMIT": True,
    "DATA": str(DATA_DIR),
    "V1_TEST_CSV": str(test_path),
    "OUT": str(ARTIFACT),
    "Path": Path,
}
t0 = time.perf_counter()
exec(compile(cell_source, f"{NOTEBOOK.name}:cell-{cell_index}", "exec"), namespace)
elapsed_s = time.perf_counter() - t0

train = pd.read_csv(DATA_DIR / "train.csv")
test = pd.read_csv(test_path, dtype={"id": str})
pred = pd.read_parquet(ARTIFACT)
assert pred.columns.tolist() == ["id", "model"]
assert pred.id.astype(str).tolist() == test.id.astype(str).tolist()
assert pred.id.is_unique and pred.model.notna().all()
assert pred.model.isin(train.model.unique()).all()

result = {
    "status": "PASS_WITH_KNOWN_RISK",
    "component": "exact source cell 34 FAST_COMMIT character n-gram LinearSVC baseline",
    "source_notebook_sha256": notebook_sha,
    "source_cell": cell_index,
    "source_cell_sha256": hashlib.sha256(cell_source.encode()).hexdigest(),
    "data": {
        "train_rows": len(train),
        "test_rows": len(test),
        "train_csv_sha256": sha256(DATA_DIR / "train.csv"),
        "test_csv_sha256": sha256(test_path),
    },
    "environment": {"python": __import__("platform").python_version(), "scikit_learn": __import__("sklearn").__version__},
    "elapsed_s": round(elapsed_s, 3),
    "prediction_rows": len(pred),
    "prediction_counts": {str(k): int(v) for k, v in pred.model.value_counts().items()},
    "artifact": str(ARTIFACT.relative_to(ROOT)),
    "artifact_sha256": sha256(ARTIFACT),
    "score": None,
    "scope_note": "Visible 3-row CPU fallback only. Not the six-reader S10 ensemble, GLM likelihood stage, hidden test inference, V22 historical version, or a competition score.",
}
RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(result, indent=2, ensure_ascii=False))
