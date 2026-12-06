"""Isolate N02's FAST_COMMIT PB115 synthetic-likelihood smoke on local assets.

The Notebook is not executed. Cells 30-32 are materialized as local modules/
metadata, then the original FAST_COMMIT branch of cell 34 is executed. Only
Kaggle temp/output paths are redirected. The generated likelihood scores are
synthetic exactly as in the Notebook smoke; this does not produce model scores.
"""
from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
RUN_DIR = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/source/N02/latest/0-730-residual-sibling-gating-pb115-hybrid.ipynb"
DATA = ROOT / "reproduction/data/official"
PB115_DIR = ROOT / "reproduction/data/pb115"
V1_DIR = RUN_DIR / "v1"
V1_OUT = RUN_DIR / "v1-output"
SMOKE_TMP = RUN_DIR / "synthetic-likelihood"
OUT = RUN_DIR / "fast-commit-placeholder.parquet"
MANIFEST = RUN_DIR / "pb115_smoke_manifest.json"
LOG = RUN_DIR / "pb115_smoke.log"
V1_DIR.mkdir(parents=True, exist_ok=True)
V1_OUT.mkdir(parents=True, exist_ok=True)
SMOKE_TMP.mkdir(parents=True, exist_ok=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def cell_source(nb: dict, index: int) -> str:
    return "".join(nb["cells"][index].get("source", []))


nb_bytes = NOTEBOOK.read_bytes()
notebook_sha = hashlib.sha256(nb_bytes).hexdigest()
nb = json.loads(nb_bytes)
cell30_original = cell_source(nb, 30)
cell31_original = cell_source(nb, 31)
assert cell30_original.startswith("%%writefile /kaggle/temp/v1/v1_token_features.py\n")
assert cell31_original.startswith("%%writefile /kaggle/temp/v1/v1_stage.py\n")
cell30_body = cell30_original.split("\n", 1)[1]
cell31_body = cell31_original.split("\n", 1)[1]
(V1_DIR / "v1_token_features.py").write_text(cell30_body)
(V1_DIR / "v1_stage.py").write_text(cell31_body)

cell32_original = cell_source(nb, 32)
model_path = "Path('/kaggle/temp/v1/ll_model.json')"
assert cell32_original.count(model_path) == 2
cell32_local = cell32_original.replace(model_path, f"Path({str(V1_DIR / 'll_model.json')!r})")
ns = {"Path": Path}
exec(compile(cell32_local, f"{NOTEBOOK}#cell32-path-adapted", "exec"), ns)

cell34_original = cell_source(nb, 34)
smoke_path = "Path('/kaggle/temp/v1-pb115-smoke')"
assert cell34_original.count(smoke_path) == 1
cell34_local = cell34_original.replace(smoke_path, f"Path({str(SMOKE_TMP)!r})")

train_path = DATA / "train.csv"
test_path = DATA / "test.csv"
assert train_path.is_file() and test_path.is_file()
test = pd.read_csv(test_path, dtype={"id": str})
# Cell 23's original FAST_COMMIT branch starts with this constant placeholder;
# cell 34's component smoke must leave it as-is.
pd.DataFrame({"id": test.id, "model": "gpt-5.5"}).to_parquet(OUT, index=False)

v1_model = json.loads((V1_DIR / "ll_model.json").read_text())
assert v1_model["format"] == "ntl-v1-ll-model-1"
sys.path.insert(0, str(V1_DIR))
namespace = {
    "Path": Path,
    "np": np,
    "pd": pd,
    "json": json,
    "os": __import__("os"),
    "sys": sys,
    "time": time,
    "FAST_COMMIT": True,
    "V1_ENABLED": True,
    "V1_DIR": V1_DIR,
    "V1_OUT": V1_OUT,
    "PB115_DIR": str(PB115_DIR),
    "DATA": str(DATA),
    "V1_TEST_CSV": str(test_path),
    "OUT": str(OUT),
    "display": lambda value: None,
}

with LOG.open("w") as log:
    with contextlib.redirect_stdout(log):
        exec(compile(cell34_local, f"{NOTEBOOK}#cell34-path-adapted", "exec"), namespace)

module = __import__("v1_stage")
ll_18 = np.asarray(namespace["_ll_pb"])
ll_m3 = np.asarray(namespace["_m3_pb"])
delta = np.asarray(namespace["_d0"])
out = pd.read_parquet(OUT)
assert ll_18.shape == (5, 18) and np.isfinite(ll_18).all()
assert ll_m3.shape == (5, 18) and np.isfinite(ll_m3).all()
assert delta.shape == (5, 18) and np.isfinite(delta).all()
assert out.model.eq("gpt-5.5").all()

asset_paths = [PB115_DIR / name for name in ("spec.json", "flash_features.csv", "glm53_features.csv", "paired_token_features.parquet")]
assert all(p.is_file() for p in asset_paths)
manifest = {
    "target_id": "N02",
    "variant": "FAST_COMMIT PB115 synthetic-likelihood component smoke",
    "executed_notebook": False,
    "source_notebook": str(NOTEBOOK.relative_to(ROOT)),
    "source_notebook_sha256": notebook_sha,
    "source_cells": {
        "30_sha256_original": hashlib.sha256(cell30_original.encode()).hexdigest(),
        "31_sha256_original": hashlib.sha256(cell31_original.encode()).hexdigest(),
        "32_sha256_original": hashlib.sha256(cell32_original.encode()).hexdigest(),
        "34_sha256_original": hashlib.sha256(cell34_original.encode()).hexdigest(),
        "30_magic_removed_to_materialize_module": True,
        "31_magic_removed_to_materialize_module": True,
        "32_kaggle_model_path_redirects": 2,
        "34_synthetic_score_path_redirects": 1,
    },
    "runtime": {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": importlib.metadata.version("scikit-learn"),
        "lightgbm": importlib.metadata.version("lightgbm"),
    },
    "inputs": {
        "train_rows": len(pd.read_csv(train_path)),
        "test_rows": len(test),
        "pb115": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in asset_paths},
    },
    "synthetic_smoke": {
        "rng_seed": 7,
        "score_rows": 100,
        "score_offsets": [0, 20, 40, 60, 80, 100],
        "selected_ids": namespace["_sids"],
        "fit_and_predict_pb115_ll18_shape": list(ll_18.shape),
        "fit_and_predict_pb115_ll18_finite": bool(np.isfinite(ll_18).all()),
        "marginal_logodds_shape": list(ll_m3.shape),
        "hybrid_delta_shape": list(delta.shape),
        "hybrid_delta_finite": bool(np.isfinite(delta).all()),
        "hybrid_calibration": namespace["_ci"],
        "no_heldout_score": True,
        "reason": "Synthetic likelihood arrays are used and selected feature IDs may be in official train; this checks shapes/numerics only.",
    },
    "output": {
        "path": str(OUT.relative_to(ROOT)),
        "sha256": sha256(OUT),
        "rows": len(out),
        "columns": out.columns.tolist(),
        "constant_placeholder_remains": bool(out.model.eq("gpt-5.5").all()),
    },
    "scope_note": "Validates N02's PB115 calibrated-head code path only; not GLM inference, N02 ensemble inference, or a score.",
}
MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(manifest["synthetic_smoke"], indent=2, ensure_ascii=False))
print("placeholder output remains", manifest["output"]["constant_placeholder_remains"])
