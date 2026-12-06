"""Run N03's original NTL660 core_votes against the verified local NTL666 cache."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import ast
import importlib.util
import json
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
SOURCE = REPO / "reproduction" / "runs" / "NTL-R01" / "source" / "N03" / "latest" / "0-730-the-model-lineup.ipynb"
OFFICIAL = REPO / "reproduction" / "data" / "official"
PREFIT = REPO / "reproduction" / "data" / "n02-fast-smoke" / "asset-audits" / "ntl666-prefit"
N02_MODULE = REPO / "reproduction" / "runs" / "NTL-R01" / "N02" / "local-assessment" / "ntl660_readout.py"
N02_VOTES = REPO / "reproduction" / "runs" / "NTL-R01" / "N02" / "local-assessment" / "ntl666_test_component_votes.npz"


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def without_docstring(source: str) -> ast.Module:
    tree = ast.parse(source)
    if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
        tree.body.pop(0)
    return tree


def main() -> None:
    notebook = json.loads(SOURCE.read_text())
    cell = "".join(notebook["cells"][12].get("source", []))
    assert cell.startswith("%%writefile ntl660_readout.py\n")
    code = cell.split("\n", 1)[1]
    n02_code = N02_MODULE.read_text()
    assert ast.dump(without_docstring(code)) == ast.dump(without_docstring(n02_code)), "N02/N03 readout logic differs"
    module_path = HERE / "ntl660_readout.py"
    module_path.write_text(code)
    spec = importlib.util.spec_from_file_location("n03_ntl660_readout", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)

    test = pd.read_csv(OFFICIAL / "test.csv", dtype={"id": str})
    votes = module.core_votes(str(PREFIT), test.text.fillna("").astype(str).tolist())
    assert set(votes) == {"svc4", "tfidf", "distort"}
    assert all(value.shape == (len(test), 18) and np.isfinite(value).all() for value in votes.values())
    predictions = pd.DataFrame({"id": test.id.astype(str), "model": np.asarray(module.LABELS)[sum(votes.values()).argmax(axis=1)]})
    predictions_path = HERE / "ntl666_core_votes_predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    votes_path = HERE / "ntl666_core_votes.npz"
    np.savez_compressed(votes_path, ids=test.id.to_numpy(dtype=str), labels=np.asarray(module.LABELS), **votes)

    with np.load(N02_VOTES, allow_pickle=False) as n02, np.load(votes_path, allow_pickle=False) as n03:
        equal = {key: bool(np.array_equal(n02[key], n03[key])) for key in n02.files}
    assert all(equal.values()), equal
    manifest = {
        "target": "N03",
        "variant": "original NTL666 core_votes component inference",
        "timestamp_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "executed_notebook": False,
        "source_notebook_sha256": digest(SOURCE),
        "source_cell": 12,
        "source_cell_code_sha256": sha256(code.encode()).hexdigest(),
        "shared_core_cache": "reproduction/data/n02-fast-smoke/asset-audits/ntl666-prefit",
        "prefit_archive_sha256": digest(REPO / "reproduction" / "data" / "n02-fast-smoke" / "asset-audits" / "ntl666-prefit.local.zip"),
        "shared_readout_ast_equal_to_n02_after_docstring_removal": True,
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "official_test_rows": len(test),
        "outputs": {key: {"shape": list(value.shape), "finite": bool(np.isfinite(value).all())} for key, value in votes.items()},
        "npz_sha256": digest(votes_path),
        "csv_sha256": digest(predictions_path),
        "exact_array_equality_to_n02": equal,
        "score_available": False,
        "scope_note": "Component only: original N03 NTL660 reader logic on public unlabeled test rows; not the complete N03 ensemble or a Kaggle score.",
    }
    manifest_path = HERE / "ntl666_core_votes_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print("manifest_sha256", digest(manifest_path))


if __name__ == "__main__":
    main()
