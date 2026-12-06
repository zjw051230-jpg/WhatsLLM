"""Create a diagnostic Kaggle copy that logs, but does not change, N09 EOS handling."""

import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
N09 = HERE.parent
SOURCE_DIR = N09 / "deploy"
DEST_DIR = N09 / "deploy-eos-audit"
CODE_NAME = "two-stage-lora-on-the-public-pool.ipynb"
SOURCE_NOTEBOOK = SOURCE_DIR / CODE_NAME
SOURCE_METADATA = SOURCE_DIR / "kernel-metadata.json"
DEST_DIR.mkdir(exist_ok=True)

nb = json.loads(SOURCE_NOTEBOOK.read_text())
metadata = json.loads(SOURCE_METADATA.read_text())
needle = "tok = AutoTokenizer.from_pretrained(base_dir)\n"
insertion = (
    needle
    + '    print(f"N09 EOS audit: token={tok.eos_token!r}; id={tok.eos_token_id}", flush=True)\n'
)
changed = []
for idx, cell in enumerate(nb["cells"]):
    source = "".join(cell.get("source", []))
    if needle in source:
        if source.count(needle) != 1:
            raise RuntimeError(f"unexpected tokenizer initialization count in cell {idx}")
        cell["source"] = source.replace(needle, insertion).splitlines(keepends=True)
        changed.append(idx)
if changed != [5]:
    raise RuntimeError(f"expected one diagnostic insertion in cell 5, found {changed}")

metadata["id"] = "zhangjiaweii/ntl-r01-n09-eos-audit"
metadata["title"] = "NTL R01 N09 EOS Audit"
out_nb = DEST_DIR / CODE_NAME
out_meta = DEST_DIR / "kernel-metadata.json"
out_nb.write_text(json.dumps(nb, ensure_ascii=False, separators=(",", ":")) + "\n")
out_meta.write_text(json.dumps(metadata, indent=2) + "\n")

source_nb = json.loads(SOURCE_NOTEBOOK.read_text())
for idx, cell in enumerate(nb["cells"]):
    normalized = "".join(cell.get("source", []))
    if idx == 5:
        normalized = normalized.replace(insertion, needle)
    if normalized != "".join(source_nb["cells"][idx].get("source", [])):
        raise RuntimeError(f"unexpected code change in cell {idx}")

audit = {
    "source_sha256": hashlib.sha256(SOURCE_NOTEBOOK.read_bytes()).hexdigest(),
    "candidate_sha256": hashlib.sha256(out_nb.read_bytes()).hexdigest(),
    "candidate_slug": metadata["id"],
    "changed_cells": changed,
    "change": "one print of tokenizer eos_token and eos_token_id immediately after AutoTokenizer load",
    "prediction_logic_changed": False,
    "is_private": metadata["is_private"],
}
(DEST_DIR / "package-audit.json").write_text(json.dumps(audit, indent=2) + "\n")
print(json.dumps(audit, indent=2))
