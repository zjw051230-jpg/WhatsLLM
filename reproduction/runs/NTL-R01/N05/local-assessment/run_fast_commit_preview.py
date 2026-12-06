"""Execute N05 FAST_COMMIT's final calibration preview cells in isolation.

The notebook itself is never executed. The model/prediction code in cells 40 and
41 is read from the immutable original notebook; only OUT and the proof JSON
destination are redirected into this local-assessment directory.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[5]
RUN_DIR = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N05/original/name-that-llm-0-730-what-moved-the-board.ipynb"
DATA = ROOT / "reproduction/data/official"
OUT = RUN_DIR / "preview_submission.parquet"
PROOF = RUN_DIR / "preview_variant-proof.json"
MANIFEST = RUN_DIR / "preview_run_manifest.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


nb_bytes = NOTEBOOK.read_bytes()
notebook_sha = hashlib.sha256(nb_bytes).hexdigest()
nb = json.loads(nb_bytes)
cell40 = "".join(nb["cells"][40].get("source", []))
cell41_original = "".join(nb["cells"][41].get("source", []))
proof_literal = "Path('/kaggle/working/variant-proof.json')"
assert cell41_original.count(proof_literal) == 1
cell41 = cell41_original.replace(proof_literal, f"Path({str(PROOF)!r})")

train_path = DATA / "train.csv"
test_path = DATA / "test.csv"
assert train_path.is_file() and test_path.is_file()
ns = {
    "Path": Path,
    "pd": pd,
    "TfidfVectorizer": TfidfVectorizer,
    "LinearSVC": LinearSVC,
    "DATA": str(DATA),
    "V1_TEST_CSV": str(test_path),
    "OUT": str(OUT),
    "FAST_COMMIT": True,
}

# Keep the original cell code and estimator parameters intact.
exec(compile(cell40, f"{NOTEBOOK}#cell40", "exec"), ns)
exec(compile(cell41, f"{NOTEBOOK}#cell41", "exec"), ns)

pred = pd.read_parquet(OUT)
train = pd.read_csv(train_path)
test = pd.read_csv(test_path, dtype={"id": str})
manifest = {
    "target_id": "N05",
    "variant": "FAST_COMMIT final calibration preview",
    "executed_notebook": False,
    "source_notebook": str(NOTEBOOK.relative_to(ROOT)),
    "source_notebook_sha256": notebook_sha,
    "source_cells": {
        "40_sha256": hashlib.sha256(cell40.encode()).hexdigest(),
        "41_sha256_original": hashlib.sha256(cell41_original.encode()).hexdigest(),
        "41_sha256_executed_path_only_redirect": hashlib.sha256(cell41.encode()).hexdigest(),
        "41_output_path_redirect_count": 1,
    },
    "input_files": {
        "train_csv": str(train_path.relative_to(ROOT)),
        "train_sha256": sha256(train_path),
        "train_rows": len(train),
        "test_csv": str(test_path.relative_to(ROOT)),
        "test_sha256": sha256(test_path),
        "test_rows": len(test),
    },
    "estimator": {
        "vectorizer": "TfidfVectorizer(analyzer='char', ngram_range=(3,5), min_df=2, max_features=24000, sublinear_tf=True)",
        "classifier": "LinearSVC(C=1, random_state=113)",
        "fit_rows": len(train),
        "prediction_rows": len(test),
    },
    "output": {
        "path": str(OUT.relative_to(ROOT)),
        "sha256": sha256(OUT),
        "rows": len(pred),
        "columns": pred.columns.tolist(),
        "id_unique": bool(pred.id.is_unique),
        "id_order_matches_test": pred.id.astype(str).tolist() == test.id.astype(str).tolist(),
        "all_labels_in_train": bool(pred.model.isin(train.model.unique()).all()),
        "prediction_counts": {str(k): int(v) for k, v in pred.model.value_counts().items()},
        "cell41_variant_proof_path": str(PROOF.relative_to(ROOT)),
        "cell41_variant_proof_sha256": sha256(PROOF),
    },
    "score_available": False,
    "scope_note": "This is the original lightweight FAST_COMMIT calibration SVC preview, not the N05 full model ensemble; public test has no labels.",
}
MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(manifest["output"], indent=2, ensure_ascii=False))
