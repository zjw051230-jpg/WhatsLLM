"""Run N03's visible-sample FAST_COMMIT prediction and audit cells in isolation.

The original Notebook is not executed. Cells 31 and 32 are read from the
downloaded source verbatim; only cell 32's Kaggle working-directory proof path
is redirected. The unconditional KaggleInputs.check() in cell 3 is not run
because its 47 remote mounts and 25 GGUF segments are not local.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[5]
RUN_DIR = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/source/N03/latest/0-730-the-model-lineup.ipynb"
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


notebook_bytes = NOTEBOOK.read_bytes()
notebook_sha = hashlib.sha256(notebook_bytes).hexdigest()
nb = json.loads(notebook_bytes)
cell31 = "".join(nb["cells"][31].get("source", []))
cell32_original = "".join(nb["cells"][32].get("source", []))
proof_literal = "Path('/kaggle/working/variant-proof.json')"
assert cell32_original.count(proof_literal) == 1
cell32 = cell32_original.replace(proof_literal, f"Path({str(PROOF)!r})")

train_path = DATA / "train.csv"
test_path = DATA / "test.csv"
assert train_path.is_file() and test_path.is_file()
test_rows = len(pd.read_csv(test_path))
fast_commit = test_rows < 50
assert fast_commit
ns = {
    "Path": Path,
    "pd": pd,
    "DATA": str(DATA),
    "V1_TEST_CSV": str(test_path),
    "OUT": str(OUT),
    "FAST_COMMIT": fast_commit,
}

with (RUN_DIR / "preview_run.log").open("w") as log:
    import contextlib

    with contextlib.redirect_stdout(log):
        exec(compile(cell31, f"{NOTEBOOK}#cell31", "exec"), ns)
        exec(compile(cell32, f"{NOTEBOOK}#cell32", "exec"), ns)

pred = pd.read_parquet(OUT)
train = pd.read_csv(train_path)
test = pd.read_csv(test_path, dtype={"id": str})
manifest = {
    "target_id": "N03",
    "variant": "FAST_COMMIT final char-TFIDF LinearSVC preview",
    "executed_notebook": False,
    "source_notebook": str(NOTEBOOK.relative_to(ROOT)),
    "source_notebook_sha256": notebook_sha,
    "source_cells": {
        "31_sha256": hashlib.sha256(cell31.encode()).hexdigest(),
        "32_sha256_original": hashlib.sha256(cell32_original.encode()).hexdigest(),
        "32_sha256_executed_path_only_redirect": hashlib.sha256(cell32.encode()).hexdigest(),
        "32_output_path_redirect_count": 1,
    },
    "input_files": {
        "train_csv": str(train_path.relative_to(ROOT)),
        "train_sha256": sha256(train_path),
        "train_rows": len(train),
        "test_csv": str(test_path.relative_to(ROOT)),
        "test_sha256": sha256(test_path),
        "test_rows": len(test),
    },
    "preflight": {
        "cell3_unconditional_KaggleInputs_check_executed": False,
        "reason": "Local environment lacks the 47 declared Kaggle mounts and all 25 GGUF segments.",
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
        "cell32_variant_proof_path": str(PROOF.relative_to(ROOT)),
        "cell32_variant_proof_sha256": sha256(PROOF),
    },
    "score_available": False,
    "scope_note": "Only original cells 31-32 were executed; this is the simplified visible-sample classifier, not the N03 model lineup or a Kaggle full-path run.",
}
MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(manifest["output"], indent=2, ensure_ascii=False))
