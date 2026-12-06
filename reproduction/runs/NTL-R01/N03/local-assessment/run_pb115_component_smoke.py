"""Exercise N03's active PB115 feature head with synthetic likelihood scores."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import platform
import sys

import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
SOURCE = REPO / "reproduction" / "runs" / "NTL-R01" / "source" / "N03" / "latest" / "0-730-the-model-lineup.ipynb"
STAGE_DIR = HERE / "embedded-stage"
PB115 = REPO / "reproduction" / "data" / "pb115"
TRAIN = REPO / "reproduction" / "data" / "official" / "train.csv"


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    sys.path.insert(0, str(STAGE_DIR))
    module_path = STAGE_DIR / "prefix_variant_stage.py"
    spec = importlib.util.spec_from_file_location("n03_prefix_variant_stage", module_path)
    stage = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(stage)

    model = json.loads((STAGE_DIR / "ll_model.json").read_text())
    flash = pd.read_csv(PB115 / "flash_features.csv", dtype={"id": str}).head(5)
    glm = pd.read_csv(PB115 / "glm53_features.csv", dtype={"id": str}).head(5)
    ids = flash.id.tolist()
    assert ids == glm.id.tolist() and len(ids) == 5

    rng = np.random.default_rng(7)
    scores = np.column_stack([
        -np.abs(rng.normal(size=100)),
        np.abs(rng.normal(size=100)) + 1.0,
        np.abs(rng.normal(size=100)) + 5.0,
        rng.integers(0, 20, size=100).astype(np.float32),
    ]).astype(np.float32)
    offsets = np.array([0, 20, 40, 60, 80, 100], dtype=np.int64)
    work = HERE / "synthetic-likelihood"
    work.mkdir(exist_ok=True)
    flash_scores = work / "flash_scores.npz"
    glm_scores = work / "glm53_scores.npz"
    np.savez(flash_scores, ids=np.asarray(ids, dtype="U"), offsets=offsets, scores=scores)
    np.savez(glm_scores, ids=np.asarray(ids, dtype="U"), offsets=offsets, scores=scores * 0.95)

    ll18, ll_m3 = stage.fit_and_predict_pb115(
        str(PB115), str(TRAIN), {"flash": flash.set_index("id"), "glm53": glm.set_index("id")},
        ids, flash_scores, glm_scores, model["classes"],
    )
    zl = stage.log_softmax(rng.normal(size=(5, 18)), 1)
    delta, cal = stage.compute_hybrid_delta(
        zl, ll18, model["classes"], model["W"], model["entropy_ref"],
        hybrid_alpha=0.50, ll_m3_override=ll_m3,
    )
    assert ll18.shape == ll_m3.shape == delta.shape == (5, 18)
    assert np.isfinite(ll18).all() and np.isfinite(ll_m3).all() and np.isfinite(delta).all()
    votes_path = HERE / "pb115_component_outputs.npz"
    np.savez_compressed(votes_path, ids=np.asarray(ids, dtype="U"), ll18=ll18, ll_m3=ll_m3, delta=delta)

    nb = json.loads(SOURCE.read_text())
    cell = "".join(nb["cells"][26].get("source", []))
    manifest = {
        "target": "N03",
        "variant": "active cell26 PB115 head with synthetic likelihood component smoke",
        "timestamp_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "executed_notebook": False,
        "source_notebook_sha256": digest(SOURCE),
        "active_stage_cell": 26,
        "active_stage_cell_code_sha256": sha256(cell.split("\n", 1)[1].encode()).hexdigest(),
        "active_stage_code_sha256": digest(module_path),
        "inputs": {
            "official_train_rows": int(pd.read_csv(TRAIN).shape[0]),
            "pb115_spec_sha256": digest(PB115 / "spec.json"),
            "flash_features_sha256": digest(PB115 / "flash_features.csv"),
            "glm53_features_sha256": digest(PB115 / "glm53_features.csv"),
            "paired_token_features_sha256": digest(PB115 / "paired_token_features.parquet"),
            "synthetic_likelihood_seed": 7,
            "synthetic_likelihood_ids": ids,
        },
        "method": {
            "features": "54 aligned GLM features + 61 paired-token features = 115",
            "18_class_head": "55% LogisticRegression(C=0.025) + 45% 3 LightGBM seeds (42, 1042, 2042)",
            "three_way_head": "marginal odds derived from the 18-class probabilities; local variable y3 is computed but unused",
            "blend_alpha": 0.50,
            "ramp": "source adds up to 0.10 marginal share over queue positions 30%-40%",
        },
        "outputs": {
            "ll18_shape": list(ll18.shape),
            "ll18_finite": bool(np.isfinite(ll18).all()),
            "ll_m3_shape": list(ll_m3.shape),
            "ll_m3_finite": bool(np.isfinite(ll_m3).all()),
            "hybrid_delta_shape": list(delta.shape),
            "hybrid_delta_finite": bool(np.isfinite(delta).all()),
            "calibration": cal,
            "npz_sha256": digest(votes_path),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "lightgbm": lightgbm.__version__,
        },
        "score_available": False,
        "scope_note": "Original N03 PB115 training/prediction functions run on real PB115 features and official train, but the token score arrays are synthetic and may correspond to IDs in train. This is numerical component validation only, not a held-out score or the full N03 inference.",
    }
    out = HERE / "pb115_component_smoke_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print("manifest_sha256", digest(out))


if __name__ == "__main__":
    main()
