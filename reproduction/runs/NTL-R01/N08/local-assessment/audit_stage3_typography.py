#!/usr/bin/env python3
"""Exercise N08's exact Stage-3 typography loop with synthetic probabilities."""

from __future__ import annotations

import hashlib
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N08/original/name-that-llm-sibling-odds.ipynb"
TRAIN = ROOT / "reproduction/data/official/train.csv"
OUT = HERE / "stage3_typography_synthetic_audit.json"
EXPECTED_CELL_SHA256 = "d9ad64ffc76fcda1fbdfce650c9364386f8ba272aa84b99c996c7e8883fb32b7"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def execute_typography_loop(labels: list[str], text: str, initial_pred: str, probs: dict[str, float]) -> dict:
    p = np.zeros((1, len(labels)), dtype=np.float64)
    for label, value in probs.items():
        p[0, labels.index(label)] = value
    p /= p.sum()
    namespace = {
        "np": np,
        "pd": pd,
        "labels": labels,
        "query_df": pd.DataFrame({"text": [text]}),
        "current_preds": np.asarray([initial_pred], dtype=object),
        "P_final": p,
    }
    exec(compile(textwrap.dedent(TYPOGRAPHY_SOURCE), "N08-original-cell52-typography", "exec"), namespace)
    return {
        "initial_prediction": initial_pred,
        "final_prediction": str(namespace["current_preds"][0]),
        "final_probability_sum": float(namespace["P_final"].sum()),
        "typo_fixed_counter": int(namespace["_typo_fixed"]),
    }


notebook = json.loads(NOTEBOOK.read_text())
stage3 = "".join(notebook["cells"][52]["source"])
assert hashlib.sha256(stage3.encode()).hexdigest() == EXPECTED_CELL_SHA256
start = stage3.rfind("\n", 0, stage3.index("_typo_fixed = 0")) + 1
end = stage3.index("        current_sub['model'] = current_preds", start)
TYPOGRAPHY_SOURCE = stage3[start:end]

labels = sorted(pd.read_csv(TRAIN).model.astype(str).unique())
case1 = execute_typography_loop(
    labels,
    "ordinary words — with curly ’ apostrophe",
    "claude-opus-5",
    {"claude-opus-5": 0.9, "gpt-5.5": 0.1},
)
case1["expectation"] = "Later curly-apostrophe rule changes an allowed spaced-em-dash Claude prediction to GPT, which is forbidden by the earlier spaced-em-dash rule."
case1["final_has_spaced_dash_violation"] = case1["final_prediction"] not in {
    "claude-opus-4-6",
    "claude-opus-5",
    "glm-5.3",
    "glm-5.3-flash",
}

case2 = execute_typography_loop(
    labels,
    "ordinary words — with curly ’ apostrophe",
    "gpt-5.5",
    {"claude-opus-5": 1.0},
)
case2["expectation"] = "Spaced-dash rule selects Claude; later curly rule zeros all Claude/GLM probabilities, leaving zero total mass and the forbidden Claude hard prediction unchanged."
case2["final_has_curly_apostrophe_violation"] = case2["final_prediction"].startswith(("claude-", "glm-"))

assert case1["final_has_spaced_dash_violation"]
assert case2["final_probability_sum"] == 0.0
assert case2["final_has_curly_apostrophe_violation"]

result = {
    "experiment": "N08 original Stage-3 typography order and zero-mass edge audit",
    "scope": "Synthetic probabilities only; exact typography loop extracted from the pinned original cell 52. No official labels or prediction frequencies are evaluated.",
    "source": {
        "notebook_sha256": sha256(NOTEBOOK),
        "cell": 52,
        "cell_sha256": EXPECTED_CELL_SHA256,
        "audited_block_sha256": hashlib.sha256(TYPOGRAPHY_SOURCE.encode()).hexdigest(),
    },
    "findings": [case1, case2],
    "interpretation": "These counterexamples establish that sequential typography edits can break an earlier invariant and that zero remaining probability mass leaves a forbidden hard label in place. They do not establish how often such inputs occur or whether full-N08 score is affected.",
}
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
print(json.dumps(result["findings"], ensure_ascii=False, indent=2))
