#!/usr/bin/env python3
"""Run N04's exact 54-feature GLM likelihood head on locally cached train features."""
from __future__ import annotations

import ast
import hashlib
import json
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
RUN_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / "reproduction/data/official"
PB115_DIR = ROOT / "reproduction/data/pb115"
NOTEBOOK = next((RUN_DIR / "source/latest").glob("*.ipynb"))
EXPECTED_NOTEBOOK_SHA256 = "a5f6addedffab0d750cc2ef20fbe51af1dd6b7851343525512a3896dcea12983"
RESULT = RUN_DIR / "minimal-cpu-check.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


notebook_sha = sha256(NOTEBOOK)
assert notebook_sha == EXPECTED_NOTEBOOK_SHA256, "N04 source/latest changed; review the selected cells before running"
nb = json.loads(NOTEBOOK.read_text())

# Cell 29 embeds the original ll_model.json string but writes it only on the full path.
asset_source = "".join(nb["cells"][29]["source"])
asset_tree = ast.parse(asset_source)
model_json_text = None
for node in ast.walk(asset_tree):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write_text" and node.args:
        try:
            candidate = ast.literal_eval(node.args[0])
        except (ValueError, TypeError):
            continue
        if isinstance(candidate, str) and candidate.startswith('{"format": "ntl-v1-ll-model-1"'):
            model_json_text = candidate
            break
assert model_json_text is not None, "embedded N04 54-feature likelihood model not found"
model = json.loads(model_json_text)
assert model["format"] == "ntl-v1-ll-model-1"
assert len(model["features"]) == 54 and model["train_rows"] == 2699

# Load the original stage definitions without executing their Kaggle CLI entry point.
stage_source = "".join(nb["cells"][31]["source"]).splitlines()
assert stage_source[0].startswith("%%writefile ")
stage_source = stage_source[1:]
main_line = next(i for i, line in enumerate(stage_source) if line.strip().startswith("if __name__") and "__main__" in line)
module_source = "\n".join(stage_source[:main_line])
namespace: dict[str, object] = {}
exec(compile(module_source, f"{NOTEBOOK.name}:cell-31-definitions", "exec"), namespace)

import numpy as np
import pandas as pd

t0 = time.perf_counter()
train = pd.read_csv(DATA_DIR / "train.csv", dtype={"id": str})
ids = train.id.astype(str).tolist()
features = {}
feature_paths = {}
for tag in ("flash", "glm53"):
    path = PB115_DIR / f"{tag}_features.csv"
    frame = pd.read_csv(path, dtype={"id": str}).set_index("id")
    assert frame.index.is_unique and set(frame.index) == set(ids)
    features[tag] = frame
    feature_paths[tag] = path

# These are the original 54-dim feature construction and calibrated linear head.
# Inputs are real cached train rows; outputs are in-sample and are not scored.
logp = namespace["member_logp"](model, features, ids)
labels = list(model["classes"])
assert logp.shape == (len(train), len(labels)) and len(labels) == 18
assert np.isfinite(logp).all()
assert np.max(np.abs(np.logaddexp.reduce(logp, axis=1))) < 1e-10

spec = json.loads((PB115_DIR / "spec.json").read_text())
paired = pd.read_parquet(PB115_DIR / "paired_token_features.parquet")
assert spec["format"] == "ntl-prefixb-115-v1"
assert len(spec["features_61"]) == 61 and set(spec["features_61"]).issubset(paired.columns)
assert paired.shape == (len(train), 61) and np.isfinite(paired.to_numpy(dtype=np.float64)).all()
elapsed_s = time.perf_counter() - t0

result = {
    "status": "PASS_WITH_KNOWN_RISK",
    "component": "exact source cell 31 build_54_matrix/member_logp; original in-notebook 54-feature likelihood fallback head",
    "source_notebook_sha256": notebook_sha,
    "source_cells": {"embedded_model": 29, "stage_definitions": 31},
    "embedded_model_sha256": hashlib.sha256(model_json_text.encode()).hexdigest(),
    "data": {
        "train_rows": len(train),
        "test_rows_scored": 0,
        "train_csv_sha256": sha256(DATA_DIR / "train.csv"),
        "flash_features_sha256": sha256(feature_paths["flash"]),
        "glm53_features_sha256": sha256(feature_paths["glm53"]),
        "paired_token_features_sha256": sha256(PB115_DIR / "paired_token_features.parquet"),
    },
    "output": {
        "shape": list(logp.shape),
        "finite": bool(np.isfinite(logp).all()),
        "max_abs_logsumexp": float(np.max(np.abs(np.logaddexp.reduce(logp, axis=1)))),
        "logp_sha256": hashlib.sha256(np.ascontiguousarray(logp, dtype=np.float64).tobytes()).hexdigest(),
        "in_sample": True,
    },
    "environment": {
        "python": __import__("platform").python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": __import__("scipy").__version__,
        "scikit_learn": __import__("sklearn").__version__,
        "lightgbm_used": False,
        "cuda_used": False,
    },
    "elapsed_s": round(elapsed_s, 3),
    "score": None,
    "scope_note": "Validated only the embedded 54-feature fallback head using real cached train features. The primary 115-feature LR/LGB test path needs per-token GLM/Flash scores that are not cached; no public test rows or competition score were produced.",
}
RESULT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(result, indent=2, ensure_ascii=False))
