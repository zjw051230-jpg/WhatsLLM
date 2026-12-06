"""Reproduce three N03 Stage 3 invariants on synthetic rows, without running the notebook."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
NOTEBOOK = ROOT / "reproduction/runs/NTL-R01/source/N03/latest/0-730-the-model-lineup.ipynb"
TRAIN = ROOT / "reproduction/data/official/train.csv"
OUT = HERE / "stage3_synthetic_smoke.json"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text())
    cell30 = "".join(notebook["cells"][30]["source"])
    for snippet in (
        "_v1_glm_mask = np.isin(current_preds, ['glm-5.3', 'glm-5.3-flash'])",
        "refined_preds[keep] = np.asarray(labels)[other[keep]]",
        "_masked[_SPACED_FORBIDDEN] = 0.0",
        "elif _has_curly and (current_preds[_i].startswith('claude-') or current_preds[_i].startswith('glm-')):",
    ):
        assert snippet in cell30, f"N03 source changed: missing {snippet!r}"

    labels = sorted(pd.read_csv(TRAIN, usecols=["model"])["model"].astype(str).unique())
    spaced_allowed = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    spaced_forbidden = np.array([label not in spaced_allowed for label in labels])
    no_curly = np.array([label.startswith("claude-") or label.startswith("glm-") for label in labels])
    no_gemini = np.array([label.startswith("gemini-") for label in labels])

    # The source applies all simultaneously triggered masks, then falls back to the first rule only.
    text = "A — B with curly “quotes”"
    has_spaced = " — " in text
    has_curly = any(c in text for c in ("’", "‘", "“", "”"))
    has_em = "—" in text
    p = np.full(len(labels), 1e-5, dtype=np.float64)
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
        masked[no_gemini] = 0.0
    empty_intersection = bool(masked.sum() == 0.0)
    assert empty_intersection
    if has_spaced and "gpt-5.5" not in spaced_allowed:
        p[spaced_forbidden] = 0.0
    elif has_curly and ("gpt-5.5".startswith("claude-") or "gpt-5.5".startswith("glm-")):
        p[no_curly] = 0.0
    elif has_em and "gpt-5.5".startswith("gemini-"):
        p[no_gemini] = 0.0
    p /= p.sum()
    fallback_label = labels[int(p.argmax())]
    composite_fallback_violates_curly = fallback_label.startswith("claude-") or fallback_label.startswith("glm-")
    assert fallback_label == "glm-5.3" and composite_fallback_violates_curly

    # Exact guard direction: it protects rows currently labeled GLM or moving GLM -> non-GLM.
    base = np.zeros((1, len(labels)), dtype=np.float64)
    base[0, labels.index("gpt-5.5")] = 1.0
    post = base.copy()
    current = np.array(["gpt-5.5"], dtype=object)
    refined = np.array(["glm-5.3"], dtype=object)
    v1_glm_mask = np.isin(current, ["glm-5.3", "glm-5.3-flash"])
    protect = (np.isin(base.argmax(1), [labels.index("glm-5.3"), labels.index("glm-5.3-flash")]) &
               (~np.isin(post.argmax(1), [labels.index("glm-5.3"), labels.index("glm-5.3-flash")])))
    v1_glm_mask |= protect
    if not v1_glm_mask[0]:
        current[0] = refined[0]
    non_glm_to_glm_allowed = bool(current[0] == "glm-5.3")
    assert non_glm_to_glm_allowed

    # Exact sibling rerank shape: current hard label can diverge from probabilities left at refined_lp.
    gpt = [label for label in labels if label.startswith("gpt-")]
    first, second = "gpt-5.5", "gpt-5.6-luna"
    assert first in gpt and second in gpt
    refined_lp = np.full(len(labels), -10.0, dtype=np.float64)
    refined_lp[labels.index(first)] = 0.0
    refined_lp[labels.index(second)] = -0.2
    delta = np.zeros(len(labels), dtype=np.float64)
    delta[labels.index(second)] = 1.0
    adjusted = refined_lp.copy()
    for prefix in ("claude-", "gpt-", "gemini-"):
        group = np.flatnonzero([label.startswith(prefix) for label in labels])
        within = delta[group]
        adjusted[group] += .55 * np.clip(within - within.mean(), -3.0, 3.0)
    win = int(refined_lp.argmax())
    other = int(adjusted.argmax())
    family = np.asarray([label.split("-")[0] for label in labels])
    top = np.sort(refined_lp)
    keep = family[win] == family[other] and (top[-1] - top[-2]) < .8
    refined_prediction = first
    if keep:
        refined_prediction = labels[other]
    p_final = np.exp(refined_lp - refined_lp.max())
    p_final /= p_final.sum()
    sibling_hard_label_differs_from_probability_argmax = refined_prediction != labels[int(p_final.argmax())]
    assert keep and sibling_hard_label_differs_from_probability_argmax

    result = {
        "experiment": "N03 Stage 3 synthetic invariant smoke; selected cell-30 logic reproduced on constructed rows",
        "scope": "Synthetic logic checks only; no Notebook execution, model prediction, score, Kaggle data, or hidden test labels.",
        "analysis_script_sha256": digest(Path(__file__).read_bytes()),
        "source": {
            "notebook_sha256": digest(NOTEBOOK.read_bytes()),
            "cell30_sha256": digest(cell30.encode()),
            "train_csv_sha256": digest(TRAIN.read_bytes()),
        },
        "cases": {
            "composite_spaced_em_dash_plus_curly_quote": {
                "all_joint_masks_zero_probability": empty_intersection,
                "fallback_label": fallback_label,
                "fallback_violates_curly_quote_rule": composite_fallback_violates_curly,
            },
            "glm_guard_direction": {
                "current_label": "gpt-5.5",
                "residual_label": "glm-5.3",
                "non_glm_to_glm_update_allowed": non_glm_to_glm_allowed,
            },
            "sibling_rerank_probability_consistency": {
                "residual_probability_argmax": labels[int(p_final.argmax())],
                "sibling_hard_label": refined_prediction,
                "hard_label_differs_from_probability_argmax": sibling_hard_label_differs_from_probability_argmax,
            },
        },
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["cases"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
