"""Decode and inspect the N03 embedded Stage-2 source without executing it."""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
import ast
import base64
import io
import json
from pathlib import Path
import tarfile

REPO = Path(__file__).resolve().parents[5]
NOTEBOOK = REPO / "reproduction" / "runs" / "NTL-R01" / "source" / "N03" / "latest" / "0-730-the-model-lineup.ipynb"
OUT = Path(__file__).resolve().parent / "embedded-stage"


def sha(data: bytes) -> str:
    return sha256(data).hexdigest()


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    cell = "".join(notebook["cells"][27].get("source", []))
    variant_cell = "".join(notebook["cells"][26].get("source", []))
    assert variant_cell.startswith("%%writefile /kaggle/working/prefix_variant_stage.py\n")
    active_variant = variant_cell.split("\n", 1)[1]
    assert "_stage_path.write_bytes(Path('/kaggle/working/prefix_variant_stage.py').read_bytes())" in cell
    tree = ast.parse(cell)
    payload = None
    embedded_python = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "V1_PAYLOAD" for t in node.targets):
            payload = ast.literal_eval(node.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "b64decode" and node.args:
            try:
                value = ast.literal_eval(node.args[0])
            except Exception:
                continue
            if isinstance(value, str) and len(value) > 1000:
                embedded_python = value
    assert payload and embedded_python
    raw = base64.b64decode(payload, validate=True)
    token_features = base64.b64decode(embedded_python, validate=True)

    # Expected hashes are explicit source literals, independently asserted here.
    assert sha(raw) == "8e955eb2ef8056a6994ea6ed9ae184f33646f8f50dee037117122c62f0d52b27"
    members = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        for member in archive.getmembers():
            path = Path(member.name)
            assert not path.is_absolute() and ".." not in path.parts and "\\" not in member.name
            assert member.isfile() and not member.issym() and not member.islnk()
            stream = archive.extractfile(member)
            assert stream is not None
            members[member.name] = stream.read()
    assert len(members) == 5
    assert sha(members["v1_stage.py"]) == "d88b0834a751770a2c250151b683701309cc66316a1b8af396e5c33e8eed5fff"
    OUT.mkdir(parents=True, exist_ok=True)
    for name, content in members.items():
        (OUT / name).write_bytes(content)
    stage = members["v1_stage.py"]
    stage_path = OUT / "v1_stage.py"
    token_path = OUT / "v1_token_features.py"
    active_path = OUT / "prefix_variant_stage.py"
    token_path.write_bytes(token_features)
    active_path.write_text(active_variant)

    parsed_members = {}
    for name, content in members.items():
        if name.endswith(".py"):
            module = ast.parse(content.decode("utf-8"))
            parsed_members[name] = {
                "lines": len(content.splitlines()),
                "top_level_functions": [n.name for n in module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))],
            }
        elif name.endswith(".json"):
            parsed_members[name] = {"keys": sorted(json.loads(content).keys())}
    decoded_module = ast.parse(stage.decode("utf-8"))
    token_module = ast.parse(token_features.decode("utf-8"))
    active_module = ast.parse(active_variant)
    manifest = {
        "target": "N03",
        "timestamp_local": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_notebook_sha256": sha(NOTEBOOK.read_bytes()),
        "source_cell": 27,
        "source_cell_sha256": sha(cell.encode()),
        "active_stage_source_cell": 26,
        "active_stage_source_cell_sha256": sha(variant_cell.encode()),
        "active_stage_code_sha256": sha(active_variant.encode()),
        "active_stage_lines": len(active_variant.splitlines()),
        "active_stage_top_level_functions": [n.name for n in active_module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))],
        "active_stage_written_over_verified_base_v1_stage": True,
        "embedded_tar": {
            "bytes": len(raw),
            "sha256": sha(raw),
            "members": {name: {"bytes": len(content), "sha256": sha(content)} for name, content in sorted(members.items())},
            "static_parse_results": parsed_members,
            "note": "Each Python member was parsed as AST; ll_model.json was parsed as JSON. Nothing was imported or executed.",
        },
        "embedded_stage": {
            "bytes": len(stage),
            "sha256": sha(stage),
            "lines": len(stage.splitlines()),
            "top_level_functions": [n.name for n in decoded_module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))],
            "path": str(stage_path.relative_to(REPO)),
        },
        "embedded_token_features": {
            "bytes": len(token_features),
            "sha256": sha(token_features),
            "lines": len(token_features.splitlines()),
            "top_level_functions": [n.name for n in token_module.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))],
            "path": str(token_path.relative_to(REPO)),
        },
        "active_stage_path": str(active_path.relative_to(REPO)),
        "executed": False,
        "note": "Payload bytes and source-declared hashes verified. Decoded Python was only parsed as AST; neither source was imported or executed.",
    }
    manifest_path = OUT / "inspection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print("manifest_sha256", sha(manifest_path.read_bytes()))


if __name__ == "__main__":
    main()
