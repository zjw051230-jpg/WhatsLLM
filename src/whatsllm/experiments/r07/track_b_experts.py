"""Track B: Soft-Family Conditional Sibling Experts (B1) & GLM/Kimi Cross-Family Experts (B2).

Strictly outer-fold safe: every feature pipeline, nuisance whitener, sibling expert, and
GLM/Kimi cross-family expert fits ONLY on outer fold k's training split (40 official Dev
prompts + P1 + P2). Baseline 7-group OOFs are NEVER sliced to train experts; they are
combined ONLY via pre-declared fixed mixing coefficients alpha / eta!
"""

from __future__ import annotations

import argparse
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
    MULTI_CLASS_FAMILIES,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    load_baseline_7group_oof,
    normalize_probs,
    paired_prompt_cluster_bootstrap,
    save_oof_and_manifest,
    scope_metadata,
    verify_r06_split_and_load_datasets,
)
from whatsllm.experiments.r07.prompt_deconfound import (
    fit_matched_pairwise_fe_linear,
    fit_prompt_nuisance_whitener,
)
from whatsllm.experiments.r07.track_a1_matched_prompt import SinglePassageA1FeaturePipeline
from whatsllm.experiments.r07.track_a2_neural_deconfounded import (
    fit_fold_fused_embeddings,
    load_aligned_frozen_embeddings,
)


def apply_soft_family_sibling_mix(
    p_base: np.ndarray,
    sibling_conditionals: dict[str, np.ndarray],
    *,
    alpha: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Hold family probability mass P_f(x) FIXED; mix conditional log-odds inside multi-class families."""
    p_b = normalize_probs(p_base, eps=eps)
    out = p_b.copy()
    for fam, members in FAMILY_MEMBERS.items():
        if fam not in sibling_conditionals or len(members) < 2:
            continue
        idxs = [LABEL_TO_IDX[m] for m in members]
        pf = p_b[:, idxs].sum(axis=1, keepdims=True)  # Fixed family mass P_f(x)
        q_base = np.clip(p_b[:, idxs] / np.maximum(pf, eps), eps, 1.0)
        q_base = q_base / q_base.sum(axis=1, keepdims=True)

        q_exp = np.clip(sibling_conditionals[fam], eps, 1.0)
        q_exp = q_exp / q_exp.sum(axis=1, keepdims=True)

        log_q = (1.0 - alpha) * np.log(q_base) + alpha * np.log(q_exp)
        log_q -= log_q.max(axis=1, keepdims=True)
        q_new = np.exp(log_q)
        q_new = q_new / q_new.sum(axis=1, keepdims=True)
        out[:, idxs] = pf * q_new
    return normalize_probs(out, eps=eps)


def apply_cross_family_logodds_residual(
    p_base: np.ndarray,
    *,
    p_glm_vs_claude: np.ndarray | None = None,
    p_glm_ovr: np.ndarray | None = None,
    p_kimi_vs_conf: np.ndarray | None = None,
    p_kimi_ovr: np.ndarray | None = None,
    eta_glm: float = 0.20,
    eta_kimi: float = 0.20,
    max_shift: float = 1.5,
    eps: float = 1e-12,
) -> np.ndarray:
    """Bounded, outer-fold-safe soft log-odds residual shift for GLM and Kimi cross-family errors.

    Uses the expert's centered log-odds relative to its training prior log(pi/(1-pi)) so a
    neutral passage receives zero shift and non-target classes are not distorted.
    """
    p_b = normalize_probs(p_base, eps=eps)
    logp = np.log(p_b)

    glm_idxs = [LABEL_TO_IDX["glm-5.3"], LABEL_TO_IDX["glm-5.3-flash"]]
    claude_idxs = [LABEL_TO_IDX[m] for m in FAMILY_MEMBERS["anthropic"]]
    kimi_idx = LABEL_TO_IDX["kimi-k3"]

    if p_glm_vs_claude is not None and eta_glm > 0.0:
        # Gate smoothly by P(zai U anthropic) so GLM-vs-Claude expert only acts when passage is in GLM/Claude manifold!
        gate = p_b[:, glm_idxs].sum(axis=1) + p_b[:, claude_idxs].sum(axis=1)
        # Centered log-odds relative to balanced binary expert (prior 0.5 -> log-odds 0)
        p_g = np.clip(p_glm_vs_claude, 1e-4, 1.0 - 1e-4)
        lo_gc = np.clip(np.log(p_g / (1.0 - p_g)), -max_shift, max_shift)
        if p_glm_ovr is not None:
            p_o = np.clip(p_glm_ovr, 1e-4, 1.0 - 1e-4)
            lo_ovr = np.clip(np.log(p_o / (1.0 - p_o)), -max_shift, max_shift)
            shift = eta_glm * (0.65 * gate * lo_gc + 0.35 * lo_ovr)
        else:
            shift = eta_glm * gate * lo_gc
        for gi in glm_idxs:
            logp[:, gi] += shift

    if p_kimi_vs_conf is not None and eta_kimi > 0.0:
        conf_idxs = [LABEL_TO_IDX[m] for m in FAMILY_MEMBERS["openai"] + FAMILY_MEMBERS["anthropic"]] + [kimi_idx]
        gate_k = p_b[:, conf_idxs].sum(axis=1)
        p_k = np.clip(p_kimi_vs_conf, 1e-4, 1.0 - 1e-4)
        lo_kc = np.clip(np.log(p_k / (1.0 - p_k)), -max_shift, max_shift)
        if p_kimi_ovr is not None:
            p_ko = np.clip(p_kimi_ovr, 1e-4, 1.0 - 1e-4)
            lo_ko = np.clip(np.log(p_ko / (1.0 - p_ko)), -max_shift, max_shift)
            shift_k = eta_kimi * (0.65 * gate_k * lo_kc + 0.35 * lo_ko)
        else:
            shift_k = eta_kimi * gate_k * lo_kc
        logp[:, kimi_idx] += shift_k

    logp -= logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return normalize_probs(e / e.sum(axis=1, keepdims=True), eps=eps)


def run_track_b(
    root: pathlib.Path = pathlib.Path("."),
    emb_dir: pathlib.Path = pathlib.Path("runs/NTL-R07/frozen_embeddings"),
    *,
    backbones: list[str] | None = None,
    svd_dim: int = 384,
    pca_dim_per_backbone: int = 192,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if backbones is None:
        backbones = ["modernbert-large", "deberta-v3-large", "qwen3-8b-base", "qwen3-14b-base"]

    data = verify_r06_split_and_load_datasets(root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    p_7g, _ = load_baseline_7group_oof(root)

    mats, id_to_row = load_aligned_frozen_embeddings(emb_dir, backbones)
    dev_id_to_pos = {str(rid): pos for pos, rid in enumerate(dev["id"].astype(str))}

    # Collect OOF conditional sibling probabilities (sparse+style only vs fused sparse+style+frozen_neural)
    sib_sparse: dict[str, np.ndarray] = {f: np.zeros((len(dev), len(FAMILY_MEMBERS[f])), dtype=np.float64) for f in MULTI_CLASS_FAMILIES}
    sib_fused: dict[str, np.ndarray] = {f: np.zeros((len(dev), len(FAMILY_MEMBERS[f])), dtype=np.float64) for f in MULTI_CLASS_FAMILIES}
    flat18_fused = np.zeros((len(dev), NUM_CLASSES), dtype=np.float64)
    flat18_reweighted = np.zeros((len(dev), NUM_CLASSES), dtype=np.float64)

    # Collect OOF B2 binary expert probabilities (calibrated balanced class-mass binary experts!)
    oof_glm_vs_claude = np.zeros(len(dev), dtype=np.float64)
    oof_glm_ovr = np.zeros(len(dev), dtype=np.float64)
    oof_kimi_vs_conf = np.zeros(len(dev), dtype=np.float64)
    oof_kimi_ovr = np.zeros(len(dev), dtype=np.float64)

    for fold in range(5):
        f_start = time.perf_counter()
        train_df, val_df = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=True)
        val_positions = [dev_id_to_pos[str(rid)] for rid in val_df["id"].astype(str)]
        tr_rows = np.asarray([id_to_row[str(rid)] for rid in train_df["id"].astype(str)], dtype=np.int64)
        va_rows = np.asarray([id_to_row[str(rid)] for rid in val_df["id"].astype(str)], dtype=np.int64)

        y_tr = np.asarray([LABEL_TO_IDX[m] for m in train_df["model"]], dtype=np.int64)
        sw_tr = compute_d2_class_weights(train_df["model"].tolist(), train_df["source_group"].tolist())
        pkeys_tr = train_df["prompt_key"].tolist()
        src_tr = train_df["source_group"].tolist()

        # Sparse+style block (strictly fit on fold k)
        pipe_a1 = SinglePassageA1FeaturePipeline(svd_dim=svd_dim, seed=seed + fold)
        Xsp_tr = pipe_a1.fit_transform(train_df["text"].tolist())
        Xsp_va = pipe_a1.transform(val_df["text"].tolist())

        # Frozen neural block (strictly fit on fold k)
        Xnn_tr, Xnn_va, _ = fit_fold_fused_embeddings(mats, tr_rows, va_rows, pca_dim_per_backbone=pca_dim_per_backbone, seed=seed + fold)

        # Fused representation (balanced block norm)
        Xsp_tr_n = Xsp_tr / np.maximum(np.linalg.norm(Xsp_tr, axis=1, keepdims=True), 1e-8)
        Xsp_va_n = Xsp_va / np.maximum(np.linalg.norm(Xsp_va, axis=1, keepdims=True), 1e-8)
        Xnn_tr_n = Xnn_tr / np.maximum(np.linalg.norm(Xnn_tr, axis=1, keepdims=True), 1e-8)
        Xnn_va_n = Xnn_va / np.maximum(np.linalg.norm(Xnn_va, axis=1, keepdims=True), 1e-8)
        Xfus_tr = np.hstack([Xsp_tr_n, Xnn_tr_n])
        Xfus_va = np.hstack([Xsp_va_n, Xnn_va_n])

        # Matched Control for B1: Flat 18-class deconfounded model on EXACT same fused features
        w18 = fit_prompt_nuisance_whitener(Xfus_tr, pkeys_tr, y_tr, src_tr, num_classes=NUM_CLASSES, lambda_prompt=6.0, lambda_ridge=0.08, l2_normalize=True)
        Z18_tr, Z18_va = w18.transform(Xfus_tr), w18.transform(Xfus_va)
        c18 = fit_matched_pairwise_fe_linear(Z18_tr, y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=0.50, l2_reg=2e-3, max_iter=350)
        flat18_fused[val_positions] = c18.predict_proba(Z18_va)

        # Matched Control for B2: Flat 18-class with upweighted GLM (1.5x) & Kimi (1.3x) sample weights
        sw_rew = sw_tr.copy()
        for idx_r, m in enumerate(train_df["model"]):
            if m.startswith("glm-"):
                sw_rew[idx_r] *= 1.5
            elif m == "kimi-k3":
                sw_rew[idx_r] *= 1.3
        c18_rew = fit_matched_pairwise_fe_linear(Z18_tr, y_tr, pkeys_tr, src_tr, sw_rew, num_classes=NUM_CLASSES, beta_pair=0.50, l2_reg=2e-3, max_iter=350)
        flat18_reweighted[val_positions] = c18_rew.predict_proba(Z18_va)

        # B1: Dedicated within-family conditional sibling experts (ONLY on family f training rows!)
        for fam in MULTI_CLASS_FAMILIES:
            members = FAMILY_MEMBERS[fam]
            nf = len(members)
            m2local = {m: i for i, m in enumerate(members)}
            f_mask = train_df["model"].isin(members).to_numpy()
            y_f = np.asarray([m2local[m] for m in train_df.loc[f_mask, "model"]], dtype=np.int64)
            pk_f = train_df.loc[f_mask, "prompt_key"].tolist()
            src_f = train_df.loc[f_mask, "source_group"].tolist()
            sw_f = sw_tr[f_mask]

            # Sparse+style sibling expert
            wf_sp = fit_prompt_nuisance_whitener(Xsp_tr[f_mask], pk_f, y_f, src_f, num_classes=nf, lambda_prompt=6.0, lambda_ridge=0.10, l2_normalize=True)
            cf_sp = fit_matched_pairwise_fe_linear(wf_sp.transform(Xsp_tr[f_mask]), y_f, pk_f, src_f, sw_f, num_classes=nf, beta_pair=0.60, l2_reg=2e-3, max_iter=350)
            sib_sparse[fam][val_positions] = cf_sp.predict_proba(wf_sp.transform(Xsp_va))

            # Fused sparse+style+frozen_neural sibling expert
            wf_fu = fit_prompt_nuisance_whitener(Xfus_tr[f_mask], pk_f, y_f, src_f, num_classes=nf, lambda_prompt=6.0, lambda_ridge=0.10, l2_normalize=True)
            cf_fu = fit_matched_pairwise_fe_linear(wf_fu.transform(Xfus_tr[f_mask]), y_f, pk_f, src_f, sw_f, num_classes=nf, beta_pair=0.60, l2_reg=2e-3, max_iter=350)
            sib_fused[fam][val_positions] = cf_fu.predict_proba(wf_fu.transform(Xfus_va))

        # B2a: GLM-vs-Claude matched-prompt binary expert (exploits ALL 246 matched GLM+Claude prompts!)
        gc_mask = train_df["model"].isin(FAMILY_MEMBERS["zai"] + FAMILY_MEMBERS["anthropic"]).to_numpy()
        y_gc = np.asarray([1 if m.startswith("glm-") else 0 for m in train_df.loc[gc_mask, "model"]], dtype=np.int64)
        pk_gc = train_df.loc[gc_mask, "prompt_key"].tolist()
        src_gc = train_df.loc[gc_mask, "source_group"].tolist()
        # Balanced binary weights (equal mass on GLM vs Claude, 2:1 official:external!)
        sw_gc = np.zeros(len(y_gc), dtype=np.float64)
        for cls_b in (0, 1):
            for is_o, mass in ((True, 2.0 / 3.0), (False, 1.0 / 3.0)):
                mm = (y_gc == cls_b) & (np.asarray([s == "official" for s in src_gc]) == is_o)
                if mm.sum() > 0:
                    sw_gc[mm] = (0.5 * mass) / mm.sum()
        # Fit nuisance whitener using the 7-class subset (2 GLM + 5 Claude — ALL 246 prompts have all 7!)
        y_gc7 = np.asarray([{m: i for i, m in enumerate(FAMILY_MEMBERS["zai"] + FAMILY_MEMBERS["anthropic"])}[m] for m in train_df.loc[gc_mask, "model"]], dtype=np.int64)
        w_gc = fit_prompt_nuisance_whitener(Xfus_tr[gc_mask], pk_gc, y_gc7, src_gc, num_classes=7, lambda_prompt=6.0, lambda_ridge=0.10, l2_normalize=True)
        c_gc = fit_matched_pairwise_fe_linear(w_gc.transform(Xfus_tr[gc_mask]), y_gc, pk_gc, src_gc, sw_gc, num_classes=2, beta_pair=0.60, l2_reg=2e-3, max_iter=350)
        oof_glm_vs_claude[val_positions] = c_gc.predict_proba(w_gc.transform(Xfus_va))[:, 1]

        # B2a-OVR: GLM vs Rest (balanced binary, on Z18 prompt-whitened space!)
        y_govr = np.asarray([1 if m.startswith("glm-") else 0 for m in train_df["model"]], dtype=np.int64)
        sw_govr = np.zeros(len(y_govr), dtype=np.float64)
        for cls_b in (0, 1):
            for is_o, mass in ((True, 2.0 / 3.0), (False, 1.0 / 3.0)):
                mm = (y_govr == cls_b) & (np.asarray([s == "official" for s in src_tr]) == is_o)
                if mm.sum() > 0:
                    sw_govr[mm] = (0.5 * mass) / mm.sum()
        c_govr = fit_matched_pairwise_fe_linear(Z18_tr, y_govr, pkeys_tr, src_tr, sw_govr, num_classes=2, beta_pair=0.50, l2_reg=2e-3, max_iter=350)
        oof_glm_ovr[val_positions] = c_govr.predict_proba(Z18_va)[:, 1]

        # B2b: Kimi vs {OpenAI, Claude} matched-prompt binary expert + Kimi OVR
        kc_models = ["kimi-k3"] + FAMILY_MEMBERS["openai"] + FAMILY_MEMBERS["anthropic"]
        kc_mask = train_df["model"].isin(kc_models).to_numpy()
        y_kc = np.asarray([1 if m == "kimi-k3" else 0 for m in train_df.loc[kc_mask, "model"]], dtype=np.int64)
        pk_kc = train_df.loc[kc_mask, "prompt_key"].tolist()
        src_kc = train_df.loc[kc_mask, "source_group"].tolist()
        sw_kc = np.zeros(len(y_kc), dtype=np.float64)
        for cls_b in (0, 1):
            for is_o, mass in ((True, 2.0 / 3.0), (False, 1.0 / 3.0)):
                mm = (y_kc == cls_b) & (np.asarray([s == "official" for s in src_kc]) == is_o)
                if mm.sum() > 0:
                    sw_kc[mm] = (0.5 * mass) / mm.sum()
        c_kc = fit_matched_pairwise_fe_linear(Z18_tr[kc_mask], y_kc, pk_kc, src_kc, sw_kc, num_classes=2, beta_pair=0.60, l2_reg=2e-3, max_iter=350)
        oof_kimi_vs_conf[val_positions] = c_kc.predict_proba(Z18_va)[:, 1]

        y_kovr = np.asarray([1 if m == "kimi-k3" else 0 for m in train_df["model"]], dtype=np.int64)
        sw_kovr = np.zeros(len(y_kovr), dtype=np.float64)
        for cls_b in (0, 1):
            for is_o, mass in ((True, 2.0 / 3.0), (False, 1.0 / 3.0)):
                mm = (y_kovr == cls_b) & (np.asarray([s == "official" for s in src_tr]) == is_o)
                if mm.sum() > 0:
                    sw_kovr[mm] = (0.5 * mass) / mm.sum()
        c_kovr = fit_matched_pairwise_fe_linear(Z18_tr, y_kovr, pkeys_tr, src_tr, sw_kovr, num_classes=2, beta_pair=0.50, l2_reg=2e-3, max_iter=350)
        oof_kimi_ovr[val_positions] = c_kovr.predict_proba(Z18_va)[:, 1]

        print(f"[Track B fold {fold}] done in {time.perf_counter()-f_start:.1f}s", flush=True)

    # Standalone sibling accuracy diagnostics on ground-truth family rows
    standalone_sibling_diag = {}
    for fam in MULTI_CLASS_FAMILIES:
        members = FAMILY_MEMBERS[fam]
        m2i = {m: i for i, m in enumerate(members)}
        idxs = [LABEL_TO_IDX[m] for m in members]
        mask = dev["model"].isin(members).to_numpy()
        yt = np.asarray([m2i[m] for m in dev.loc[mask, "model"]], dtype=np.int64)
        acc_7g = float(np.mean(p_7g[mask][:, idxs].argmax(axis=1) == yt))
        acc_flat18 = float(np.mean(flat18_fused[mask][:, idxs].argmax(axis=1) == yt))
        acc_sp = float(np.mean(sib_sparse[fam][mask].argmax(axis=1) == yt))
        acc_fu = float(np.mean(sib_fused[fam][mask].argmax(axis=1) == yt))
        standalone_sibling_diag[fam] = {
            "n_rows": int(mask.sum()),
            "base_7g_conditional_acc": round(acc_7g, 4),
            "flat18_fused_conditional_acc": round(acc_flat18, 4),
            "sibling_sparse_acc": round(acc_sp, 4),
            "sibling_fused_acc": round(acc_fu, 4),
        }
        print(f"  [Sibling {fam:10s}] 7g={acc_7g:.4f} | flat18={acc_flat18:.4f} | sib_sparse={acc_sp:.4f} | sib_fused={acc_fu:.4f}", flush=True)

    # Evaluate B1 + B2 variants cleanly on top of baseline 7g (plus standalone flat18_fused!)
    flat18_sib_conds = {
        fam: flat18_fused[:, [LABEL_TO_IDX[m] for m in FAMILY_MEMBERS[fam]]]
        for fam in MULTI_CLASS_FAMILIES
    }
    candidates = {
        "B_standalone_flat18_fused_deconf": flat18_fused,
        "B1_ctrl_flat18_conditional_a025": apply_soft_family_sibling_mix(p_7g, flat18_sib_conds, alpha=0.25),
        "B1_sibling_sparse_style_a025": apply_soft_family_sibling_mix(p_7g, sib_sparse, alpha=0.25),
        "B1_sibling_fused_deconfounded_a015": apply_soft_family_sibling_mix(p_7g, sib_fused, alpha=0.15),
        "B1_sibling_fused_deconfounded_a025": apply_soft_family_sibling_mix(p_7g, sib_fused, alpha=0.25),
        "B1_sibling_fused_deconfounded_a035": apply_soft_family_sibling_mix(p_7g, sib_fused, alpha=0.35),
        "B2_ctrl_flat_reweighted": flat18_reweighted,
        "B2_glm_vs_claude_expert_eta020": apply_cross_family_logodds_residual(p_7g, p_glm_vs_claude=oof_glm_vs_claude, p_glm_ovr=oof_glm_ovr, eta_glm=0.20, eta_kimi=0.0),
        "B2_glm_kimi_experts_eta015": apply_cross_family_logodds_residual(p_7g, p_glm_vs_claude=oof_glm_vs_claude, p_glm_ovr=oof_glm_ovr, p_kimi_vs_conf=oof_kimi_vs_conf, p_kimi_ovr=oof_kimi_ovr, eta_glm=0.15, eta_kimi=0.15),
        "B2_glm_kimi_experts_eta025": apply_cross_family_logodds_residual(p_7g, p_glm_vs_claude=oof_glm_vs_claude, p_glm_ovr=oof_glm_ovr, p_kimi_vs_conf=oof_kimi_vs_conf, p_kimi_ovr=oof_kimi_ovr, eta_glm=0.25, eta_kimi=0.25),
        "B1_plus_B2_combined_a025_e020": apply_cross_family_logodds_residual(
            apply_soft_family_sibling_mix(p_7g, sib_fused, alpha=0.25),
            p_glm_vs_claude=oof_glm_vs_claude, p_glm_ovr=oof_glm_ovr,
            p_kimi_vs_conf=oof_kimi_vs_conf, p_kimi_ovr=oof_kimi_ovr,
            eta_glm=0.20, eta_kimi=0.20,
        ),
    }

    summary: dict[str, Any] = {
        "experiment_id": "R07_B_sibling_and_glm_kimi_experts",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "standalone_sibling_diag": standalone_sibling_diag,
        "results": {},
        **scope_metadata(),
    }

    for cname, pv in candidates.items():
        ev = evaluate_oof_probabilities(dev, pv, name=cname)
        ev["bootstrap_vs_7g"] = paired_prompt_cluster_bootstrap(dev, pv, p_7g)
        save_oof_and_manifest(root / "runs/NTL-R07/B" / cname, dev, pv, experiment_id=cname, metrics=ev)
        summary["results"][cname] = {
            "ba": ev["balanced_accuracy_18"],
            "macro_f1": ev["macro_f1"],
            "ll": ev["multi_class_log_loss"],
            "family_hits": ev["family_hits"],
            "within_family_errors": ev["within_family_errors"],
            "cross_family_errors": ev["cross_family_errors"],
            "glm53_rec": ev["per_class_recall"]["glm-5.3"],
            "glm53f_rec": ev["per_class_recall"]["glm-5.3-flash"],
            "kimi_rec": ev["per_class_recall"]["kimi-k3"],
            "bootstrap_vs_7g": ev["bootstrap_vs_7g"],
        }
        print(
            f"  [TRACK B {cname:36s}] BA={ev['balanced_accuracy_18']:.6f} (dBA={ev['bootstrap_vs_7g']['observed_delta_ba']:+.6f}) "
            f"LL={ev['multi_class_log_loss']:.6f} within={ev['within_family_errors']} cross={ev['cross_family_errors']} "
            f"glm53={ev['per_class_recall']['glm-5.3']:.2f} glmF={ev['per_class_recall']['glm-5.3-flash']:.2f} kimi={ev['per_class_recall']['kimi-k3']:.2f}",
            flush=True,
        )

    (root / "research/NTL-R07/track_b_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--emb-dir", type=pathlib.Path, default=pathlib.Path("runs/NTL-R07/frozen_embeddings"))
    args = parser.parse_args()
    run_track_b(root=args.root, emb_dir=args.emb_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
