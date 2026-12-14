"""Track D: Disciplined Fixed Fusion, Structured-Noise Ablation & Unified NTL-R07 Reporting Tables.

Hard anti-leakage boundaries:
- Historical 900-row Wave-1/Wave-2 OOFs are combined ONLY with pre-declared fixed weights
  (never sliced to meta-fit weights on outer folds).
- Also runs a Track D structured external-label-noise ablation (P1-only vs D2 vs bounded
  source-confidence downweighting vs matched-size random downsampling under simulated
  within-family sibling misrouting on external rows) strictly inside outer folds k=0..4!
- Generates canonical metrics.csv, paired_bootstrap.csv, per_class.csv, and confusion_summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import time
from typing import Any

import numpy as np
import pandas as pd

from whatsllm.experiments.r07.common import (
    BOOTSTRAP_SEED,
    FAMILY_MAP,
    FAMILY_MEMBERS,
    LABELS,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    load_baseline_7group_oof,
    logpool_probs,
    normalize_probs,
    paired_prompt_cluster_bootstrap,
    save_oof_and_manifest,
    scope_metadata,
    sha256_file,
    verify_r06_split_and_load_datasets,
)
from whatsllm.experiments.r07.track_a1b_sparse_pccfe import (
    build_sparse_feature_views,
    fit_pccfe_sparse_linear,
    predict_proba_sparse,
)


def _load_r07_oof(path: pathlib.Path, dev: pd.DataFrame) -> np.ndarray:
    df = pd.read_parquet(path).sort_values("id").reset_index(drop=True)
    assert list(df["id"].astype(str)) == list(dev["id"].astype(str)), f"ID mismatch in {path}"
    cols = [f"prob_{l}" for l in LABELS]
    return normalize_probs(np.column_stack([df[c].to_numpy(dtype=np.float64) for c in cols]))


def run_structured_noise_ablation(
    dev: pd.DataFrame,
    p1: pd.DataFrame,
    p2: pd.DataFrame,
    *,
    corrupt_rate: float = 0.15,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Track D structured noise test: simulate 15% within-family sibling misrouting on external rows ONLY.

    Compares on exact 5-fold outer CV (true Dev labels NEVER modified!):
    - D_noise_P1_only_clean_ref    : Clean P1-only reference
    - D_noise_D2_unmitigated       : D2 with 15% structured sibling misrouting on external rows
    - D_noise_D2_bounded_downweight: D2 with bounded external confidence downweight (4:1 official:ext)
    - D_noise_D2_matched_subsample : Matched-size random external downsampling (50% external rows)
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    def _corrupt_external_labels(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        for i in range(len(out)):
            if out["source_group"].iloc[i] == "official":
                continue
            lbl = str(out["model"].iloc[i])
            fam = FAMILY_MAP[lbl]
            sibs = [m for m in FAMILY_MEMBERS[fam] if m != lbl]
            if sibs and rng.random() < corrupt_rate:
                out.iat[i, out.columns.get_loc("model")] = str(rng.choice(sibs))
        return out

    variants = (
        "D_noise_P1_only_clean_ref",
        "D_noise_D2_unmitigated",
        "D_noise_D2_bounded_downweight",
        "D_noise_D2_matched_subsample",
    )
    oofs = {v: np.zeros((len(dev), NUM_CLASSES), dtype=np.float64) for v in variants}
    dev_id_to_pos = {str(rid): pos for pos, rid in enumerate(dev["id"].astype(str))}

    for fold in range(5):
        tr_p1, va = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=False)
        tr_d2, _ = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=True)
        val_pos = [dev_id_to_pos[str(rid)] for rid in va["id"].astype(str)]

        tr_d2_noisy = _corrupt_external_labels(tr_d2)
        # Matched subsample: keep all official + 50% random external prompts
        ext_pks = sorted(tr_d2_noisy.loc[tr_d2_noisy["source_group"] != "official", "prompt_key"].unique())
        keep_ext = set(rng.choice(ext_pks, size=len(ext_pks) // 2, replace=False).tolist())
        tr_sub = tr_d2_noisy[(tr_d2_noisy["source_group"] == "official") | (tr_d2_noisy["prompt_key"].isin(keep_ext))].reset_index(drop=True)

        configs = [
            ("D_noise_P1_only_clean_ref", tr_p1, 2.0),
            ("D_noise_D2_unmitigated", tr_d2_noisy, 2.0),
            ("D_noise_D2_bounded_downweight", tr_d2_noisy, 4.0),
            ("D_noise_D2_matched_subsample", tr_sub, 2.0),
        ]
        for vname, tr_df, ratio in configs:
            Xtr, Xva = build_sparse_feature_views(tr_df["text"].tolist(), va["text"].tolist(), include_decontented=False)
            ytr = np.asarray([LABEL_TO_IDX[m] for m in tr_df["model"]], dtype=np.int64)
            sw = compute_d2_class_weights(tr_df["model"].tolist(), tr_df["source_group"].tolist(), official_to_external_ratio=ratio)
            W, b, _ = fit_pccfe_sparse_linear(Xtr, ytr, tr_df["prompt_key"].tolist(), sw, num_classes=NUM_CLASSES, beta_pccfe=0.50, l2_reg=1.5e-4, max_iter=200)
            oofs[vname][val_pos] = predict_proba_sparse(Xva, W, b)

    results = {}
    for vname, pv in oofs.items():
        ev = evaluate_oof_probabilities(dev, pv, name=vname)
        results[vname] = {
            "ba": ev["balanced_accuracy_18"],
            "macro_f1": ev["macro_f1"],
            "ll": ev["multi_class_log_loss"],
            "within_family_errors": ev["within_family_errors"],
            "cross_family_errors": ev["cross_family_errors"],
        }
        print(f"  [TRACK D NOISE {vname:30s}] BA={ev['balanced_accuracy_18']:.6f} LL={ev['multi_class_log_loss']:.6f}", flush=True)
    return {"corrupt_rate": corrupt_rate, "elapsed_sec": round(time.perf_counter() - t0, 2), "results": results}


def run_track_d(root: pathlib.Path = pathlib.Path("."), *, run_noise_ablation: bool = True) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = verify_r06_split_and_load_datasets(root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    p_7g, group_probs = load_baseline_7group_oof(root)
    p_b03 = group_probs["G1_lexical"]
    g7_list = [group_probs[g] for g in sorted(group_probs)]
    g4_core = [group_probs[g] for g in ("G1_lexical", "G2_modernbert", "G3_deberta", "G4_causal_lora")]

    # Discover ALL completed R07 OOFs under runs/NTL-R07/{A1,A1b,A2,B,C}/
    r07_oofs: dict[str, np.ndarray] = {}
    r07_paths: dict[str, str] = {}
    for oof_path in sorted((root / "runs/NTL-R07").rglob("oof.parquet")):
        exp_id = oof_path.parent.name
        if exp_id.startswith("D_fixed_") or exp_id.startswith("C3_stress_"):
            continue
        r07_oofs[exp_id] = _load_r07_oof(oof_path, dev)
        r07_paths[exp_id] = str(oof_path.relative_to(root))

    print(f"[Track D] Discovered {len(r07_oofs)} completed R07 model OOFs", flush=True)

    # Pre-declared fixed blends (strictly zero outer-fold meta-fitting!)
    fixed_blends: dict[str, np.ndarray] = {
        "BASELINE_logpool_7group_equal": p_7g,
        "BASELINE_B03_D2": p_b03,
        "BASELINE_4core_equal": logpool_probs(g4_core),
    }

    # Add pre-declared R07 group additions when present
    if "A1b_sparse_pccfe_multiview_b065" in r07_oofs:
        p_a1b = r07_oofs["A1b_sparse_pccfe_multiview_b065"]
        fixed_blends["D_fixed_7g_plus_A1b_multiview"] = logpool_probs(g7_list + [p_a1b])
        fixed_blends["D_fixed_7g_replace_G1_with_A1b"] = logpool_probs([p_a1b] + [group_probs[g] for g in sorted(group_probs) if g != "G1_lexical"])

    if "A2_matched_pairwise_fe_frozen" in r07_oofs:
        p_a2 = r07_oofs["A2_matched_pairwise_fe_frozen"]
        fixed_blends["D_fixed_7g_plus_A2_frozen_pffe"] = logpool_probs(g7_list + [p_a2])
        fixed_blends["D_fixed_4core_plus_A2_frozen_pffe"] = logpool_probs(g4_core + [p_a2])

    if "A2_hardneg_supcon_plus_ce_frozen" in r07_oofs:
        p_a2s = r07_oofs["A2_hardneg_supcon_plus_ce_frozen"]
        fixed_blends["D_fixed_7g_plus_A2_supcon"] = logpool_probs(g7_list + [p_a2s])

    if "A1b_sparse_pccfe_multiview_b065" in r07_oofs and "A2_matched_pairwise_fe_frozen" in r07_oofs:
        p_a1b = r07_oofs["A1b_sparse_pccfe_multiview_b065"]
        p_a2 = r07_oofs["A2_matched_pairwise_fe_frozen"]
        fixed_blends["D_fixed_7g_plus_A1b_A2_9group_equal"] = logpool_probs(g7_list + [p_a1b, p_a2])
        fixed_blends["D_fixed_4core_plus_A1b_A2_6group_equal"] = logpool_probs(g4_core + [p_a1b, p_a2])
        fixed_blends["D_fixed_R07_standalone_A1b_A2_equal"] = logpool_probs([p_a1b, p_a2])

    if "B1_plus_B2_combined_a025_e020" in r07_oofs and "A2_matched_pairwise_fe_frozen" in r07_oofs:
        p_b12 = r07_oofs["B1_plus_B2_combined_a025_e020"]
        p_a2 = r07_oofs["A2_matched_pairwise_fe_frozen"]
        fixed_blends["D_fixed_B1B2_plus_A2_075_025"] = logpool_probs([p_b12, p_a2], weights=[0.75, 0.25])

    if "B1_plus_B2_combined_a025_e020" in r07_oofs and "A1b_sparse_pccfe_multiview_b065" in r07_oofs and "A2_matched_pairwise_fe_frozen" in r07_oofs:
        p_b12 = r07_oofs["B1_plus_B2_combined_a025_e020"]
        p_a1b = r07_oofs["A1b_sparse_pccfe_multiview_b065"]
        p_a2 = r07_oofs["A2_matched_pairwise_fe_frozen"]
        fixed_blends["D_fixed_B1B2_plus_A1b_A2_060_020_020"] = logpool_probs([p_b12, p_a1b, p_a2], weights=[0.60, 0.20, 0.20])

    if "C1_raw_plus_decontented_multiview" in r07_oofs and "A2_matched_pairwise_fe_frozen" in r07_oofs:
        fixed_blends["D_fixed_7g_plus_A2_C1mv_9group"] = logpool_probs(g7_list + [r07_oofs["A2_matched_pairwise_fe_frozen"], r07_oofs["C1_raw_plus_decontented_multiview"]])

    # Evaluate ALL models + fixed blends uniformly and emit canonical CSVs
    all_eval_map = {**fixed_blends, **r07_oofs}
    metrics_rows = []
    boot_rows = []
    per_class_rows = []
    full_evals = {}

    for name, pv in all_eval_map.items():
        ev = evaluate_oof_probabilities(dev, pv, name=name)
        b_7g = paired_prompt_cluster_bootstrap(dev, pv, p_7g)
        b_b03 = paired_prompt_cluster_bootstrap(dev, pv, p_b03)
        full_evals[name] = {**ev, "bootstrap_vs_7g": b_7g, "bootstrap_vs_b03": b_b03}
        if name.startswith("D_fixed_"):
            save_oof_and_manifest(root / "runs/NTL-R07/D" / name, dev, pv, experiment_id=name, metrics=full_evals[name])

        metrics_rows.append({
            "experiment_id": name,
            "balanced_accuracy_18": round(ev["balanced_accuracy_18"], 6),
            "delta_ba_vs_7g": round(b_7g["observed_delta_ba"], 6),
            "macro_f1": round(ev["macro_f1"], 6),
            "multi_class_log_loss": round(ev["multi_class_log_loss"], 6),
            "delta_ll_vs_7g": round(b_7g["observed_delta_ll"], 6),
            "exact_hits": ev["exact_hits"],
            "family_hits": ev["family_hits"],
            "within_family_errors": ev["within_family_errors"],
            "cross_family_errors": ev["cross_family_errors"],
            "glm53_recall": round(ev["per_class_recall"]["glm-5.3"], 4),
            "glm53_flash_recall": round(ev["per_class_recall"]["glm-5.3-flash"], 4),
            "kimi_recall": round(ev["per_class_recall"]["kimi-k3"], 4),
            "training_scope": "LOCAL_RESEARCH_ONLY",
            "competition_submission_scope_status": "NOT_SUBMISSION_CLEARED",
        })
        boot_rows.append({
            "candidate": name,
            "reference": "logpool_7group_equal",
            "observed_delta_ba": round(b_7g["observed_delta_ba"], 6),
            "delta_ba_ci95_low": round(b_7g["delta_ba_ci95_low"], 6),
            "delta_ba_ci95_high": round(b_7g["delta_ba_ci95_high"], 6),
            "prob_delta_ba_gt_0": round(b_7g["prob_delta_ba_gt_0"], 4),
            "observed_delta_ll": round(b_7g["observed_delta_ll"], 6),
            "delta_ll_ci95_low": round(b_7g["delta_ll_ci95_low"], 6),
            "delta_ll_ci95_high": round(b_7g["delta_ll_ci95_high"], 6),
            "n_clusters": b_7g["n_clusters"],
            "n_draws": b_7g["n_draws"],
            "seed": b_7g["seed"],
        })
        row_pc = {"experiment_id": name}
        for lbl in LABELS:
            row_pc[lbl] = round(ev["per_class_recall"][lbl], 4)
        per_class_rows.append(row_pc)

    metrics_rows.sort(key=lambda r: -r["balanced_accuracy_18"])
    out_dir = root / "research/NTL-R07"
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname, rows in [
        ("metrics.csv", metrics_rows),
        ("paired_bootstrap.csv", boot_rows),
        ("per_class.csv", per_class_rows),
    ]:
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print("\n=== TOP 12 NTL-R07 MODELS & FIXED BLENDS (900-ROW DEV OOF) ===", flush=True)
    for r in metrics_rows[:12]:
        print(
            f"  {r['experiment_id']:40s} | BA={r['balanced_accuracy_18']:.6f} ({r['delta_ba_vs_7g']:+.4f}) "
            f"| LL={r['multi_class_log_loss']:.4f} | within={r['within_family_errors']} cross={r['cross_family_errors']} "
            f"| glm={r['glm53_recall']:.2f}/{r['glm53_flash_recall']:.2f} kimi={r['kimi_recall']:.2f}",
            flush=True,
        )

    noise_res = run_structured_noise_ablation(dev, p1, p2) if run_noise_ablation else None

    summary = {
        "experiment_id": "R07_D_disciplined_fusion_and_eval",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_r07_models": len(r07_oofs),
        "top_10_by_ba": metrics_rows[:10],
        "structured_noise_ablation": noise_res,
        **scope_metadata(),
    }
    (out_dir / "track_d_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--skip-noise", action="store_true")
    args = parser.parse_args()
    run_track_d(root=args.root, run_noise_ablation=not args.skip_noise)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
