"""Run the N02 FAST_COMMIT residual and GPTTrio smoke cells on local train/test."""
from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[5]
RUN_DIR = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/source/N02/latest/0-730-residual-sibling-gating-pb115-hybrid.ipynb"
DATA = ROOT / "reproduction/data/official"
OUT = RUN_DIR / "fast-commit-placeholder.parquet"
LOG = RUN_DIR / "residual_smoke.log"
MANIFEST = RUN_DIR / "residual_smoke_manifest.json"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


notebook_bytes = NOTEBOOK.read_bytes()
nb = json.loads(notebook_bytes)
cell5 = "".join(nb["cells"][5].get("source", []))
assert cell5.startswith("%%writefile pngy_residual.py\n")
residual_source = cell5.split("\n", 1)[1]
(RUN_DIR / "pngy_residual.py").write_text(residual_source)

cell22 = "".join(nb["cells"][22].get("source", []))
tree = ast.parse(cell22)
module_source = ast.literal_eval(tree.body[1].value.args[0])
(RUN_DIR / "gpt_trio.py").write_text(module_source)
sys.path.insert(0, str(RUN_DIR))

train_path, test_path = DATA / "train.csv", DATA / "test.csv"
assert OUT.is_file() and train_path.is_file() and test_path.is_file()
test = pd.read_csv(test_path, dtype={"id": str})
source36 = "".join(nb["cells"][36].get("source", [])).splitlines()
# Execute the original FAST_COMMIT else-smoke and output checks, stopping before
# the later Kaggle-only CUDA/wheel diagnostic block (cell 36 lines 162+).
cell36 = "\n".join(source36[:160])
namespace = {
    "Path": Path,
    "np": np,
    "pd": pd,
    "json": json,
    "os": __import__("os"),
    "shutil": __import__("shutil"),
    "subprocess": __import__("subprocess"),
    "time": __import__("time"),
    "FAST_COMMIT": True,
    "DATA": str(DATA),
    "V1_TEST_CSV": str(test_path),
    "OUT": str(OUT),
    "display": lambda value: None,
}

with LOG.open("w") as log:
    with contextlib.redirect_stdout(log):
        exec(compile(cell36, f"{NOTEBOOK}#cell36-fast-commit-prefix", "exec"), namespace)

refined = np.asarray(namespace["_lp"])
labels = namespace["_lbs"]
base = np.zeros_like(refined)
family_errors = {}
for family in ("claude-", "gpt-", "gemini-", "glm-"):
    cols = [i for i, label in enumerate(labels) if label.startswith(family)]
    if cols:
        family_errors[family] = float(np.max(np.abs(logsumexp(base[:, cols], axis=1) - logsumexp(refined[:, cols], axis=1))))

final = pd.read_parquet(OUT)
manifest = {
    "target_id": "N02",
    "variant": "FAST_COMMIT residual + GPTTrio component smoke",
    "executed_notebook": False,
    "source_notebook_sha256": sha256_bytes(notebook_bytes),
    "source_cells": {
        "5_residual_module_sha256": sha256_bytes(residual_source.encode()),
        "22_gpt_trio_module_sha256": sha256_bytes(module_source.encode()),
        "36_source_cell_sha256": sha256_bytes("\n".join(source36).encode()),
        "36_executed_lines": "1-160; stopped before Kaggle CUDA/package diagnostics at line 161",
    },
    "input_rows": {"train": len(pd.read_csv(train_path)), "test": len(test)},
    "residual_smoke": {
        "log_probability_shape": list(refined.shape),
        "finite": bool(np.isfinite(refined).all()),
        "family_log_mass_max_abs_error": family_errors,
        "fable_return_shape": list(np.asarray(namespace["_f_test"]).shape),
    },
    "gpt_trio_smoke": {
        "uniform_score_rows": 4,
        "mixed_output": np.asarray(namespace["_sm_m"]).tolist(),
        "output_rows": len(namespace["_sm_m"]),
    },
    "output_unchanged_placeholder": {
        "sha256": hashlib.sha256(OUT.read_bytes()).hexdigest(),
        "rows": len(final),
        "all_gpt_5_5": bool(final.model.eq("gpt-5.5").all()),
    },
    "score_available": False,
    "scope_note": "CPU post-processing smokes only; no N02 base logits, external GPTTrio panel/corpus, prefit core, or GLM inference was run.",
}
MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(manifest["residual_smoke"], indent=2, ensure_ascii=False))
print(json.dumps(manifest["gpt_trio_smoke"], indent=2, ensure_ascii=False))
