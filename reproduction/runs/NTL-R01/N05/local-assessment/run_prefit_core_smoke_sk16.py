"""Run N05's embedded NTL660 readout and residual on synthetic text only.

The notebook is read for two embedded module sources, but is never executed.
The versioned NTL666 prefit archive is assembled and inspected in memory, then
extracted to a temporary directory that is deleted after the smoke run.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import io
import json
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
from scipy.special import logsumexp


ROOT = Path(__file__).resolve().parents[5]
RUN_DIR = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N05/original/name-that-llm-0-730-what-moved-the-board.ipynb"
ASSET_DIR = ROOT / "reproduction/data/n02-fast-smoke/asset-audits"
PARTS_MANIFEST = ASSET_DIR / "ntl666-cache-parts.json"
OUTPUT = RUN_DIR / "prefit_core_smoke_manifest_sklearn16.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def module_body(nb: dict, cell_index: int, directive: str) -> str:
    source = "".join(nb["cells"][cell_index].get("source", []))
    lines = source.splitlines()
    assert lines and lines[0].startswith(directive), (cell_index, lines[:1])
    return "\n".join(lines[1:]) + "\n"


def literal_assignment(source: str, name: str):
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            value = node.value.args[0] if isinstance(node.value, ast.Call) else node.value
            return ast.literal_eval(value)
    raise AssertionError(f"assignment {name!r} not found")


notebook_bytes = NOTEBOOK.read_bytes()
notebook_sha = sha256_bytes(notebook_bytes)
nb = json.loads(notebook_bytes)
readout_source = module_body(nb, 21, "%%writefile ntl660_readout.py")
residual_source = module_body(nb, 16, "%%writefile pngy_residual.py")
infer_source = module_body(nb, 29, "%%writefile infer.py")
infer_labels = literal_assignment(infer_source, "LABELS")

parts_meta = json.loads(PARTS_MANIFEST.read_text())
assert parts_meta["format"] == "ntl666-cache-parts-v1"
assert parts_meta["source_dataset"] == "crtproduction/name-that-llm-open-pool"
assert parts_meta["source_dataset_version"] == 13
archive = bytearray()
part_hashes = {}
for part in parts_meta["parts"]:
    path = ASSET_DIR / part["name"]
    content = path.read_bytes()
    assert len(content) == part["bytes"], path
    archive.extend(content)
    part_hashes[part["name"]] = sha256_bytes(content)
assert len(archive) == parts_meta["archive_bytes"]
archive_sha = sha256_bytes(archive)

with zipfile.ZipFile(io.BytesIO(archive)) as zf:
    infos = zf.infolist()
    names = [entry.filename for entry in infos]
    assert len(infos) == parts_meta["files"] and len(names) == len(set(names))
    for name in names:
        member = PurePosixPath(name)
        assert not member.is_absolute() and ".." not in member.parts and member.parts[0] == "ntl666-prefit"
        assert "\\" not in name
    assert zf.testzip() is None
    assert zf.read("ntl666-prefit/COMPLETE") == b"ntl666-v14-data-numeric-v1\n"
    provenance = json.loads(zf.read("ntl666-prefit/provenance.json"))
    assert provenance["status"] == "COMPLETE"
    assert provenance["pool_rows"] == 190588 and provenance["dataset_version"] == 13
    readout_labels = None
    for key in ("svc4", "tfidf", "distort"):
        meta = json.loads(zf.read(f"ntl666-prefit/core/{key}/metadata.json"))
        assert meta["labels"] == sorted(infer_labels)
        readout_labels = meta["labels"]

    readout_ns: dict = {}
    exec(compile(readout_source, f"{NOTEBOOK}#cell21", "exec"), readout_ns)
    residual_ns: dict = {}
    exec(compile(residual_source, f"{NOTEBOOK}#cell16", "exec"), residual_ns)
    assert readout_ns["LABELS"] == readout_labels == sorted(infer_labels)

    synthetic_texts = [
        "Write a clear explanation with steps. First, identify the issue; then show an example.",
        "Although the request is brief, compare the choices and explain why one may work better.",
        "Question: How does this change? Answer: summarize the pattern and provide useful details.",
        "Consider time, cost, and quality. The best option depends on the goal and evidence.",
    ]
    # The original readout is exercised against its real, version-13 fitted
    # vectorizers/coefficients; only query text is synthetic.
    with tempfile.TemporaryDirectory(prefix="ntl666-core-smoke-") as temp_dir:
        zf.extractall(temp_dir)
        prefit_root = Path(temp_dir) / "ntl666-prefit"
        votes = readout_ns["core_votes"](prefit_root, synthetic_texts)

    expected_keys = {"svc4", "tfidf", "distort"}
    assert set(votes) == expected_keys
    vote_weights = {"svc4": 12.0, "tfidf": 0.25, "distort": 0.10}
    vote_checks = {}
    vote_hashes = {}
    for key, values in votes.items():
        assert values.shape == (len(synthetic_texts), len(readout_labels))
        assert np.isfinite(values).all()
        err = float(np.max(np.abs(logsumexp(values / vote_weights[key], axis=1))))
        assert err < 1e-7, (key, err)
        vote_checks[key] = {"shape": list(values.shape), "finite": True, "unweighted_logsumexp_max_abs_error": err}
        vote_hashes[key] = sha256_bytes(np.asarray(values, dtype="<f8").tobytes(order="C"))

    # The source residual fits only a tiny deterministic synthetic label set;
    # it is not fitted on official train rows and no accuracy is computed.
    train_texts, train_labels = [], []
    variants = [
        "We can explain the point in a concise answer.",
        "However, the details may change the final result.",
        "For example, compare the reason and the outcome.",
        "Perhaps the best choice depends on context!",
    ]
    for label_index, label in enumerate(readout_labels):
        for variant_index, phrase in enumerate(variants):
            train_texts.append(f"{phrase} Sample {label_index}-{variant_index}.")
            train_labels.append(label)
    residual = residual_ns["Residual"](readout_labels).fit(train_texts, train_labels)
    base = votes["svc4"] / vote_weights["svc4"]
    base -= logsumexp(base, axis=1, keepdims=True)
    refined = residual.predict_log_probability(base, synthetic_texts)
    assert refined.shape == base.shape and np.isfinite(refined).all()
    family_errors = {}
    for family in ("claude", "gpt", "gemini", "glm"):
        columns = [i for i, label in enumerate(readout_labels) if label.startswith(family + "-")]
        before = logsumexp(base[:, columns], axis=1)
        after = logsumexp(refined[:, columns], axis=1)
        error = float(np.max(np.abs(before - after)))
        assert error < 1e-10, (family, error)
        family_errors[family] = error
    assert float(np.max(np.abs(logsumexp(refined, axis=1)))) < 1e-10

manifest = {
    "target_id": "N05",
    "variant": "NTL666 prefitted core_votes + source residual synthetic smoke",
    "executed_notebook": False,
    "official_csv_read": False,
    "score_available": False,
    "source_notebook": str(NOTEBOOK.relative_to(ROOT)),
    "source_notebook_sha256": notebook_sha,
    "source_cells": {
        "readout_cell": 21,
        "readout_body_sha256": sha256_bytes(readout_source.encode()),
        "residual_cell": 16,
        "residual_body_sha256": sha256_bytes(residual_source.encode()),
        "infer_label_cell": 29,
        "infer_labels_match_readout": True,
    },
    "prefit_asset": {
        "manifest_path": str(PARTS_MANIFEST.relative_to(ROOT)),
        "source_dataset": provenance["dataset"],
        "source_dataset_version": provenance["dataset_version"],
        "source_dataset_license": parts_meta.get("source_dataset_license"),
        "method_source": provenance["method_source"],
        "format": parts_meta["format"],
        "parts": part_hashes,
        "archive_bytes": len(archive),
        "archive_sha256": archive_sha,
        "archive_members": len(names),
        "prefit_status": provenance["status"],
        "prefit_pool_rows": provenance["pool_rows"],
        "labels_match_source": True,
        "extracted_to_temporary_directory": True,
    },
    "synthetic_query_rows": len(synthetic_texts),
    "core_votes": vote_checks,
    "core_vote_output_sha256": vote_hashes,
    "synthetic_residual": {
        "fit_rows": len(train_texts),
        "score_computed": False,
        "shape": list(refined.shape),
        "finite": True,
        "family_log_mass_max_abs_error": family_errors,
        "output_sha256": sha256_bytes(np.asarray(refined, dtype="<f8").tobytes(order="C")),
    },
    "package_versions": {
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "scikit-learn", "joblib")
    },
    "scope_note": "Verified the embedded core readout with the local source-matched v13 fitted cache and the residual module with synthetic text/labels. This is a component smoke only, not N05 full inference or a held-out score.",
}
OUTPUT.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
print(json.dumps({"prefit_archive_sha256": archive_sha, "core_votes": vote_checks, "residual_family_errors": family_errors}, indent=2, ensure_ascii=False))
