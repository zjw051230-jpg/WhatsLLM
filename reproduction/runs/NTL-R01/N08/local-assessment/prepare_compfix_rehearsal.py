#!/usr/bin/env python3
"""Build and locally audit a private N08 checkpoint-resolution repair candidate."""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import pathlib
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[5]
N08 = ROOT / "reproduction/runs/NTL-R01/N08"
BASE_DIR = N08 / "deploy-rehearsal"
OUT_DIR = N08 / "deploy-rehearsal-compfix"
BASE_NOTEBOOK = BASE_DIR / "name-that-llm-sibling-odds.ipynb"
BASE_META = BASE_DIR / "kernel-metadata.json"
OUT_NOTEBOOK = OUT_DIR / BASE_NOTEBOOK.name
OUT_META = OUT_DIR / "kernel-metadata.json"
AUDIT = N08 / "local-assessment/compfix-rehearsal-package-audit.json"


NEW_FIND_CHECKPOINT = '''def _has_transformer_weights(directory):
    # Do not accept tokenizer files, adapter heads, or a config-only snapshot as base weights.
    patterns = ('model.safetensors', 'pytorch_model.bin',
                'model-*.safetensors', 'pytorch_model-*.bin', 'consolidated*.pth')
    return any(path.is_file()
               for pattern in patterns
               for path in pathlib.Path(directory).glob(pattern))


def find_checkpoint(model_type, hidden=None, dir_name=None):
    # The main reader already resolves and loads this exact Qwen3-8B base.
    # Reuse that pinned path for the complementary q3_8b experts.
    preferred = os.environ.get('NTL_COMP_Q3_8B_BASE')
    if not dir_name and model_type == 'qwen3' and hidden == 4096 and preferred:
        cfg_path = os.path.join(preferred, 'config.json')
        assert os.path.isfile(cfg_path), f'pinned Qwen3-8B config missing: {cfg_path}'
        with open(cfg_path) as stream:
            cfg = json.load(stream)
        assert cfg.get('model_type') == model_type and cfg.get('hidden_size') == hidden, (preferred, cfg)
        assert _has_transformer_weights(preferred), f'pinned Qwen3-8B weights missing: {preferred}'
        return preferred

    pattern = f'/kaggle/input/**/{dir_name}/config.json' if dir_name else '/kaggle/input/**/config.json'
    for cfg_path in sorted(glob.glob(pattern, recursive=True)):
        try:
            with open(cfg_path) as stream:
                cfg = json.load(stream)
        except Exception:
            continue
        matches = bool(dir_name) or (
            cfg.get('model_type') == model_type
            and (hidden is None or cfg.get('hidden_size') == hidden)
        )
        directory = os.path.dirname(cfg_path)
        if matches and _has_transformer_weights(directory):
            return directory
        if matches:
            print(f'checkpoint candidate has config but no base-model weights; skipping: {directory}', flush=True)
    return None
'''


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(cell: dict) -> str:
    value = cell.get("source", "")
    return "".join(value) if isinstance(value, list) else value


def set_source(cell: dict, value: str) -> None:
    cell["source"] = value.splitlines(keepends=True)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline = json.loads(BASE_NOTEBOOK.read_text(encoding="utf-8"))
    candidate = copy.deepcopy(baseline)
    meta = json.loads(BASE_META.read_text(encoding="utf-8"))

    comp_index = next(i for i, cell in enumerate(candidate["cells"])
                      if sources(cell).startswith("%%writefile comp_stack.py"))
    runner_index = next(i for i, cell in enumerate(candidate["cells"])
                        if "run([sys.executable, 'comp_stack.py']" in sources(cell))
    infer_index = next(i for i, cell in enumerate(candidate["cells"])
                       if "'--comp_w', '0.15'" in sources(cell))

    comp_cell = sources(candidate["cells"][comp_index])
    magic, code = comp_cell.split("\n", 1)
    start = code.index("def find_checkpoint(")
    stop = code.index("\n\n\ndef load_truncated_decoder", start)
    original_finder = code[start:stop]
    original_sort_line = next(
        line for line in original_finder.splitlines()
        if line.strip().startswith("for cfg in sorted(glob.glob(pattern")
    )
    preserved_sort_line = original_sort_line.replace("for cfg in", "for cfg_path in", 1)
    basic_sort_line = "    for cfg_path in sorted(glob.glob(pattern, recursive=True)):"
    assert NEW_FIND_CHECKPOINT.count(basic_sort_line) == 1
    new_finder = NEW_FIND_CHECKPOINT.replace(basic_sort_line, "    " + preserved_sort_line.strip(), 1)
    patched_code = code[:start] + new_finder.rstrip() + code[stop:]
    ast.parse(patched_code)
    set_source(candidate["cells"][comp_index], magic + "\n" + patched_code)

    runner = sources(candidate["cells"][runner_index])
    old_env = "env=dict(os.environ, NTL_DROP_Q35='1', NTL_PIPE_WORKERS='1')"
    new_env = "env=dict(os.environ, NTL_DROP_Q35='1', NTL_PIPE_WORKERS='1', NTL_COMP_Q3_8B_BASE=B8)"
    assert runner.count(old_env) == 1
    set_source(candidate["cells"][runner_index], runner.replace(old_env, new_env))

    diff_cells = [i for i, (a, b) in enumerate(zip(baseline["cells"], candidate["cells"]))
                  if sources(a) != sources(b)]
    assert diff_cells == [comp_index, runner_index], diff_cells
    assert sources(candidate["cells"][runner_index]).count("NTL_COMP_Q3_8B_BASE=B8") == 1
    assert sources(candidate["cells"][infer_index]) == sources(baseline["cells"][infer_index])
    for i, (a, b) in enumerate(zip(baseline["cells"], candidate["cells"])):
        if i not in diff_cells:
            assert sources(a) == sources(b)

    meta["id"] = "zhangjiaweii/ntl-r01-n08-compfix-rehearsal-200"
    meta["title"] = "NTL R01 N08 Compfix Rehearsal 200"
    meta["code_file"] = OUT_NOTEBOOK.name
    OUT_NOTEBOOK.write_text(json.dumps(candidate, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    OUT_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Exercise the actual patched finder against a config-only decoy and a weighted checkpoint.
    module = ast.parse(patched_code)
    selected = [node for node in module.body if isinstance(node, ast.FunctionDef)
                and node.name in {"_has_transformer_weights", "find_checkpoint"}]
    namespace = {"pathlib": pathlib, "os": os, "json": json}
    import glob
    namespace["glob"] = glob
    exec(compile(ast.Module(body=selected, type_ignores=[]), "comp_stack_checkpoint_finder.py", "exec"), namespace)
    with tempfile.TemporaryDirectory(prefix="n08-compfix-") as tmp:
        root = Path(tmp)
        decoy = root / "a-config-only" / "base_config"
        target = root / "z-qwen3-8b-base"
        decoy.mkdir(parents=True)
        target.mkdir(parents=True)
        config = {"model_type": "qwen3", "hidden_size": 4096}
        (decoy / "config.json").write_text(json.dumps(config))
        (target / "config.json").write_text(json.dumps(config))
        (target / "model.safetensors").write_bytes(b"weights")
        real_glob = glob.glob
        def mapped_glob(pattern, recursive=False):
            return real_glob(pattern.replace("/kaggle/input", tmp), recursive=recursive)
        namespace["glob"].glob = mapped_glob
        got = namespace["find_checkpoint"]("qwen3", 4096)
        assert Path(got) == target, (got, target)
        os.environ["NTL_COMP_Q3_8B_BASE"] = str(target)
        preferred = namespace["find_checkpoint"]("qwen3", 4096)
        assert Path(preferred) == target
        os.environ.pop("NTL_COMP_Q3_8B_BASE", None)
        namespace["glob"].glob = real_glob

    audit = {
        "purpose": "Private N08 full-path rehearsal repair for comp_stack checkpoint discovery; not a scoring change",
        "baseline_notebook": str(BASE_NOTEBOOK.relative_to(ROOT)),
        "baseline_sha256": sha256(BASE_NOTEBOOK),
        "candidate_notebook": str(OUT_NOTEBOOK.relative_to(ROOT)),
        "candidate_sha256": sha256(OUT_NOTEBOOK),
        "candidate_slug": meta["id"],
        "private_gpu": bool(meta.get("is_private") and meta.get("enable_gpu")),
        "changed_cell_indices_zero_based": diff_cells,
        "changed_cell_purposes": {
            str(comp_index): "comp_stack finder skips config-only directories and uses the already resolved, weighted Qwen3-8B B8 for q3_8b",
            str(runner_index): "pass B8 path to comp_stack child process; retain original --comp_w 0.15",
        },
        "rehearsal_rows": 200,
        "model_weights_and_blend_weight_changed": False,
        "prediction_math_changed": False,
        "source_diff_scope": "Only the checkpoint-resolution helper and its environment handoff differ from the completed rehearsal candidate.",
        "original_checkpoint_glob_sort_order_preserved": preserved_sort_line.strip() in new_finder,
        "local_static_checks": {
            "changed_cells_only_expected": diff_cells == [comp_index, runner_index],
            "modified_comp_stack_python_parses": True,
            "config_only_decoy_skipped": True,
            "weighted_checkpoint_selected": True,
            "explicit_pinned_qwen3_path_selected": True,
            "infer_invocation_and_comp_weight_remain_unchanged": True,
            "original_checkpoint_glob_sort_order_preserved": preserved_sort_line.strip() in new_finder,
        },
        "pushed": False,
        "scoring_status": "NO_SCORE; deterministic official training sample may overlap prefit assets",
    }
    AUDIT.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
