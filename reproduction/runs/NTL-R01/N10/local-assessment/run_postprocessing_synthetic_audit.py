"""Exercise selected N10 Stage-3 control-flow boundaries on synthetic values."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/N10/original/0-689-dual-svc-residual-refinement-apex.ipynb"
TRAIN = ROOT / "reproduction/data/official/train.csv"
OUT = HERE / "postprocessing_synthetic_audit.json"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    cell = "".join(notebook["cells"][36]["source"])
    for snippet in (
        "_v1_glm_mask = np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash'])",
        "_v1_glm_mask |= _protect",
        "if not _v1_glm_mask[_i]:",
        "_masked[_NO_CURLY] = 0.0",
        "elif _has_curly and (current_preds[_i].startswith('claude-') or current_preds[_i].startswith('glm-')):",
        "refined_preds[keep] = np.asarray(labels)[other[keep]]",
    ):
        assert snippet in cell, f"N10 Stage-3 source changed: missing {snippet!r}"

    labels = sorted(pd.read_csv(TRAIN, usecols=["model"])["model"].astype(str).unique())
    glm_ids = [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]
    spaced_allowed = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    spaced_forbidden = np.array([label not in spaced_allowed for label in labels])
    no_curly = np.array([label.startswith("claude-") or label.startswith("glm-") for label in labels])

    # Simulate the cell's sequential masks and first-rule fallback.
    text = "A — B with curly “quotes”"
    has_spaced = " — " in text
    has_curly = any(c in text for c in ("’", "‘", "“", "”"))
    has_em = "—" in text
    p = np.full(len(labels), 1e-6, dtype=np.float64)
    p[labels.index("glm-5.3")] = 0.50
    p[labels.index("claude-opus-5")] = 0.40
    p[labels.index("gpt-5.5")] = 0.10
    p /= p.sum()
    masked = p.copy()
    if has_spaced:
        masked[spaced_forbidden] = 0.0
    if has_curly:
        masked[no_curly] = 0.0
    if has_em:
        masked[np.array([label.startswith("gemini-") for label in labels])] = 0.0
    empty_intersection = masked.sum() == 0.0
    assert empty_intersection
    # Source fallback uses an if/elif chain and reapplies only its first condition.
    if has_spaced and "gpt-5.5" not in spaced_allowed:
        p[spaced_forbidden] = 0.0
    elif has_curly and "gpt-5.5".startswith(("claude-", "glm-")):
        p[no_curly] = 0.0
    elif has_em and "gpt-5.5".startswith("gemini-"):
        p[np.array([label.startswith("gemini-") for label in labels])] = 0.0
    p /= p.sum()
    composite_label = labels[int(p.argmax())]
    composite_fallback_violates_curly = composite_label.startswith(("claude-", "glm-"))
    assert composite_label == "glm-5.3" and composite_fallback_violates_curly

    # fable_return protects only base-GLM -> post-non-GLM and the subsequent
    # hard-label loop; the later typography loop never checks that protection.
    current = np.array(["glm-5.3"], dtype=object)
    v1_glm_mask = np.isin(current, ["glm-5.3", "glm-5.3-flash"])
    base = np.zeros((1, len(labels)))
    post = base.copy()
    protect = np.isin(base.argmax(1), glm_ids) & (~np.isin(post.argmax(1), glm_ids))
    v1_glm_mask |= protect
    assert bool(v1_glm_mask[0])
    p = np.full(len(labels), 1e-4, dtype=np.float64)
    p[labels.index("gpt-5.5")] = 0.8
    p[labels.index("glm-5.3")] = 0.2
    current_label_before_typo = current[0]
    curly_only_text = 'Quoted “text”'
    curly_only = any(c in curly_only_text for c in ("’", "‘", "“", "”"))
    if current[0].startswith("glm-") and curly_only:
        p[no_curly] = 0.0
        if p.sum() > 0:
            p /= p.sum()
            current[0] = labels[int(p.argmax())]
    protected_glm_changed_by_typo = bool(v1_glm_mask[0] and current[0] != current_label_before_typo)
    assert protected_glm_changed_by_typo and current[0] == "gpt-5.5"

    # A non-GLM V1 decision can be rewritten to GLM by the residual hard-label update.
    base2 = np.zeros((1, len(labels)))
    base2[0, labels.index("gpt-5.5")] = 1.0
    post2 = base2.copy()
    non_glm_current = np.array(["gpt-5.5"], dtype=object)
    protect2 = np.isin(base2.argmax(1), glm_ids) & (~np.isin(post2.argmax(1), glm_ids))
    mask2 = np.isin(non_glm_current, ["glm-5.3", "glm-5.3-flash"]) | protect2
    residual_prediction = "glm-5.3"
    if not mask2[0]:
        non_glm_current[0] = residual_prediction
    assert non_glm_current[0] == "glm-5.3"

    # Sibling odds update the hard prediction while P_final remains based on refined_lp.
    first, second = "gpt-5.5", "gpt-5.6-luna"
    refined_lp = np.full(len(labels), -10.0, dtype=np.float64)
    refined_lp[labels.index(first)] = 0.0
    refined_lp[labels.index(second)] = -0.2
    delta = np.zeros(len(labels), dtype=np.float64)
    delta[labels.index(second)] = 1.0
    adjusted = refined_lp.copy()
    group = np.flatnonzero([label.startswith("gpt-") for label in labels])
    adjusted[group] += 0.55 * np.clip(delta[group] - delta[group].mean(), -3.0, 3.0)
    order = np.sort(refined_lp)
    keep = (labels[int(refined_lp.argmax())].split("-")[0] == labels[int(adjusted.argmax())].split("-")[0]) and (order[-1] - order[-2] < 0.8)
    sibling_label = labels[int(adjusted.argmax())] if keep else labels[int(refined_lp.argmax())]
    p_final = np.exp(refined_lp - refined_lp.max())
    p_final /= p_final.sum()
    sibling_label_differs = sibling_label != labels[int(p_final.argmax())]
    assert keep and sibling_label == second and sibling_label_differs

    result = {
        "experiment": "N10 Stage-3 selected control-flow checks using synthetic rows",
        "scope": "Reproduces selected source logic on constructed values; does not execute cell 36, train the full residual, predict real queries, or estimate score/incident rate.",
        "source": {
            "notebook_sha256": sha256(NOTEBOOK.read_bytes()),
            "cell36_sha256": sha256(cell.encode()),
            "train_csv_sha256": sha256(TRAIN.read_bytes()),
            "script_sha256": sha256(Path(__file__).read_bytes()),
        },
        "cases": {
            "composite_spaced_dash_and_curly_quotes": {
                "joint_allowed_mass_zero": bool(empty_intersection),
                "fallback_label": composite_label,
                "fallback_violates_curly_rule": bool(composite_fallback_violates_curly),
            },
            "glm_guard_not_applied_to_late_typography": {
                "initial_v1_glm_mask": bool(v1_glm_mask[0]),
                "label_before_typography": current_label_before_typo,
                "label_after_typography": str(current[0]),
                "protected_label_changed": protected_glm_changed_by_typo,
            },
            "non_glm_to_glm_residual_update": {
                "initial_label": "gpt-5.5",
                "residual_label": str(non_glm_current[0]),
                "update_allowed": True,
            },
            "sibling_label_vs_probability": {
                "probability_argmax": labels[int(p_final.argmax())],
                "hard_label": sibling_label,
                "disagree": bool(sibling_label_differs),
            },
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["cases"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
