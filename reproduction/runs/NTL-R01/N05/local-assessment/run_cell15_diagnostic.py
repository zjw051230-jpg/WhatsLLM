#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run only N05 cell 15's labeled LR diagnostic body on cached local inputs.

This does not execute the Notebook. It reads cell 15 from original/, bypasses
the contradictory FAST_COMMIT guards, and omits only the optional matplotlib
import and chart block. The feature construction, grouped folds, LR fits, and
metrics are taken from the original diagnostic body unchanged.
"""
import json
import os
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold


ROOT = Path(__file__).resolve().parents[5]
RUN_DIR = Path(__file__).resolve().parent
SOURCE = ROOT / "reproduction/runs/NTL-R01/N05/original/0-730-what-moved-the-board.ipynb"
if not SOURCE.exists():
    SOURCE = next((ROOT / "reproduction/runs/NTL-R01/N05/original").glob("*.ipynb"))
DATA = str(ROOT / "reproduction/data/official")
PB115_DIR = str(ROOT / "reproduction/data/pb115")

notebook = json.loads(SOURCE.read_text())
source_lines = "".join(notebook["cells"][15]["source"]).splitlines()
assert source_lines[0].strip() == "if not FAST_COMMIT:"
assert source_lines[2].strip() == "if FAST_COMMIT:"
assert source_lines[3].strip() == "try:"

# Lines 6-56 are the diagnostic body. Line 5 imports matplotlib, which is
# unavailable locally; lines 58-80 are chart-only. Neither changes CV logic.
body = textwrap.dedent("\n".join(source_lines[5:56]))
namespace = {
    "DATA": DATA,
    "PB115_DIR": PB115_DIR,
    "Path": Path,
    "json": json,
    "np": np,
    "os": os,
    "pd": pd,
}
exec(compile(body, f"{SOURCE}#cell15-diagnostic-body", "exec"), namespace)

fold_sizes = []
group_overlap = []
X = namespace["_X115"]
y = namespace["_y"]
groups = namespace["_groups"]
for train_idx, valid_idx in GroupKFold(n_splits=5).split(X, y, groups):
    fold_sizes.append({"train_rows": len(train_idx), "valid_rows": len(valid_idx)})
    group_overlap.append(
        len(set(groups[train_idx]).intersection(set(groups[valid_idx])))
    )

metrics = {
    "scope": "N05 embedded LR54/LR115 diagnostic only; not N05 full inference",
    "original_notebook_executed": False,
    "source_cell_index": 15,
    "source_body_lines": "6-56; plotting import and chart-only lines omitted",
    "guard_condition": "(not FAST_COMMIT) and FAST_COMMIT; unreachable for either boolean value",
    "rows": int(len(y)),
    "prompt_groups": int(pd.Series(groups).nunique()),
    "labels": int(len(namespace["_labels"])),
    "features": {"LR54": int(namespace["_X54"].shape[1]), "LR115": int(X.shape[1])},
    "LR54_BA18": float(balanced_accuracy_score(y, namespace["_oof54"].argmax(1))),
    "LR54_GLM_binary_BA": float(
        balanced_accuracy_score(
            namespace["_y_bin"],
            (namespace["_oof54"][:, namespace["_g53"]]
             + namespace["_oof54"][:, namespace["_gf"]]) > 0.5,
        )
    ),
    "LR115_BA18": float(balanced_accuracy_score(y, namespace["_oof115"].argmax(1))),
    "LR115_GLM_binary_BA": float(
        balanced_accuracy_score(
            namespace["_y_bin"],
            (namespace["_oof115"][:, namespace["_g53"]]
             + namespace["_oof115"][:, namespace["_gf"]]) > 0.5,
        )
    ),
    "fold_sizes": fold_sizes,
    "max_prompt_group_overlap": max(group_overlap),
}
(RUN_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
print(json.dumps(metrics, indent=2))
