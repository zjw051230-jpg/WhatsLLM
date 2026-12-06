"""Reassemble N02's pinned NTL666 prefit and run original core_votes locally."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import importlib.util
import json
from pathlib import Path, PurePosixPath
import platform
import sys
import zipfile

import numpy as np
import pandas as pd
import scipy
import sklearn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[4]
ASSETS = REPO / "reproduction" / "data" / "n02-fast-smoke" / "asset-audits"
EXTRACTED = REPO / "reproduction" / "data" / "n02-fast-smoke" / "ntl666-prefit"
SOURCE = REPO / "reproduction" / "runs" / "NTL-R01" / "source" / "N02" / "latest" / "0-730-residual-sibling-gating-pb115-hybrid.ipynb"
OFFICIAL = REPO / "reproduction" / "data" / "official"


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    meta_path = ASSETS / "ntl666-cache-parts.json"
    meta = json.loads(meta_path.read_text())
    assert meta["format"] == "ntl666-cache-parts-v1"
    assert [x["name"] for x in meta["parts"]] == [
        f"ntl666-prefit.part{i:03d}.bin" for i in range(len(meta["parts"]))
    ]

    archive_path = ASSETS / "ntl666-prefit.local.zip"
    with archive_path.open("wb") as joined:
        for part in meta["parts"]:
            part_path = ASSETS / part["name"]
            assert part_path.stat().st_size == part["bytes"], part_path
            with part_path.open("rb") as stream:
                while block := stream.read(16 * 1024 * 1024):
                    joined.write(block)
    assert archive_path.stat().st_size == meta["archive_bytes"]

    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        assert len(entries) == meta["files"] == 22
        assert len(set(names)) == len(names)
        for entry in entries:
            path = PurePosixPath(entry.filename)
            assert not path.is_absolute() and ".." not in path.parts and "\\" not in entry.filename
            assert path.parts[0] == "ntl666-prefit" and not entry.is_dir()
        complete = archive.read("ntl666-prefit/COMPLETE")
        provenance = json.loads(archive.read("ntl666-prefit/provenance.json"))
        assert complete == b"ntl666-v14-data-numeric-v1\n"
        assert provenance["status"] == "COMPLETE"
        assert provenance["pool_rows"] == 190588
        assert provenance["dataset_version"] == 13
        assert provenance["dataset"] == meta["source_dataset"]
        assert provenance["dataset_version"] == meta["source_dataset_version"]
        archive.extractall(ASSETS)
    prefit = ASSETS / "ntl666-prefit"
    assert all((prefit / name).is_dir() for name in ("core/svc4", "core/tfidf", "core/distort"))

    notebook = json.loads(SOURCE.read_text())
    cell = "".join(notebook["cells"][10].get("source", []))
    assert cell.startswith("%%writefile ntl660_readout.py\n")
    code = cell.split("\n", 1)[1]
    module_path = HERE / "ntl660_readout.py"
    module_path.write_text(code)
    module_spec = importlib.util.spec_from_file_location("ntl660_readout", module_path)
    module = importlib.util.module_from_spec(module_spec)
    assert module_spec and module_spec.loader
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)

    test = pd.read_csv(OFFICIAL / "test.csv", dtype={"id": str})
    votes = module.core_votes(str(prefit), test.text.fillna("").astype(str).tolist())
    assert set(votes) == {"svc4", "tfidf", "distort"}
    assert all(value.shape == (len(test), 18) and np.isfinite(value).all() for value in votes.values())
    labels = module.LABELS
    combined = sum(votes.values())
    predictions = pd.DataFrame({
        "id": test.id.astype(str),
        "svc4_top": [labels[i] for i in votes["svc4"].argmax(axis=1)],
        "core_votes_top": [labels[i] for i in combined.argmax(axis=1)],
    })
    predictions_path = HERE / "ntl666_test_component_predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    votes_path = HERE / "ntl666_test_component_votes.npz"
    np.savez_compressed(votes_path, ids=test.id.to_numpy(dtype=str), labels=np.asarray(labels), **votes)

    result = {
        "target": "N02",
        "variant": "original NTL666 core_votes component inference",
        "timestamp_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "executed_notebook": False,
        "source_notebook": str(SOURCE.relative_to(REPO)),
        "source_notebook_sha256": digest(SOURCE),
        "source_cell": 10,
        "source_cell_code_sha256": sha256(code.encode()).hexdigest(),
        "asset_manifest": str(meta_path.relative_to(REPO)),
        "asset_manifest_sha256": digest(meta_path),
        "asset_archive_bytes": meta["archive_bytes"],
        "asset_archive_sha256": digest(archive_path),
        "provenance": provenance,
        "inputs": {"official_test_rows": len(test), "official_test_text_sha256": digest(OFFICIAL / "test.csv")},
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "outputs": {
            key: {"shape": list(value.shape), "finite": bool(np.isfinite(value).all())}
            for key, value in votes.items()
        },
        "component_prediction_rows": predictions.to_dict(orient="records"),
        "predictions_csv_sha256": digest(predictions_path),
        "votes_npz_sha256": digest(votes_path),
        "score_available": False,
        "training_overlap_note": "The embedded provenance says the official 2,699-row training set was included in fitting these cached readouts. Do not evaluate their predictions on official train as an unbiased score.",
        "scope_note": "Runs the original NTL660 Readout/core_votes on official public test texts. This is one prefit component, not the full N02 ensemble or a scored submission.",
    }
    manifest = HERE / "ntl666_core_votes_manifest.json"
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print("manifest_sha256", digest(manifest))


if __name__ == "__main__":
    main()
