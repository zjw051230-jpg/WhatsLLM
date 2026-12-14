"""Track C: De-Contented Multi-View Stylometry, Sentence-Patch Multi-Prototype Shrinkage & Format Stress.

Pre-registered variants (strictly outer-fold k=0..4, single-passage inference):
1. C1_raw_only_ctrl                 : Raw text char/word TF-IDF SVD + prompt nuisance whitener
2. C1_random_mask_ctrl              : Matched-rate random word masking control
3. C1_decontented_style_only        : Deterministic content-masked style view (function words + shape + typography)
4. C1_raw_plus_decontented_multiview: Joint multi-view (raw + de-contented style + dense stylometry) + nuisance whitener + pairwise FE
5. C2_patch_multiprototype_shrinkage: Sentence-patch late-interaction (LogSumExp MaxSim) multi-prototype shrinkage classifier
6. C3_format_stress_diagnostics     : Deterministic typography/punctuation normalization stress test (evaluating surface-shortcut sensitivity!)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from whatsllm.experiments.r07.common import (
    BOOTSTRAP_SEED,
    FUNCTION_WORD_SET,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    extract_stylometry_matrix,
    format_stress_normalize,
    load_baseline_7group_oof,
    logpool_probs,
    paired_prompt_cluster_bootstrap,
    save_oof_and_manifest,
    scope_metadata,
    transform_decontented_style_view,
    transform_random_mask_control,
    verify_r06_split_and_load_datasets,
)
from whatsllm.experiments.r07.prompt_deconfound import (
    fit_matched_pairwise_fe_linear,
    fit_prompt_nuisance_whitener,
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_passage_patches(text: str) -> list[str]:
    """Split a single passage into overlapping 2-sentence patches (deterministic, single-passage)."""
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(str(text).strip()) if s.strip()]
    if len(sents) <= 2:
        return [str(text).strip()]
    patches = [f"{sents[i]} {sents[i+1]}" for i in range(len(sents) - 1)]
    return patches


def _compute_content_mask_rate(texts: list[str]) -> float:
    """Measure exact fraction of alphabetic tokens masked by transform_decontented_style_view."""
    total_alpha = 0
    masked = 0
    for t in texts:
        for tok in re.findall(r"[A-Za-z]+(?:['’][A-Za-z]+)*", str(t)):
            total_alpha += 1
            if tok.lower() not in FUNCTION_WORD_SET:
                masked += 1
    return masked / max(total_alpha, 1)


def _fit_tfidf_svd(train_texts: list[str], val_texts: list[str], *, svd_dim: int, seed: int, is_style_tokens: bool = False) -> tuple[np.ndarray, np.ndarray, Any]:
    if is_style_tokens:
        vec = TfidfVectorizer(
            analyzer="word",
            token_pattern=r"\S+",
            ngram_range=(1, 3),
            lowercase=False,
            min_df=2,
            max_features=60000,
            sublinear_tf=True,
            dtype=np.float64,
        )
        Xtr_sp = vec.fit_transform(train_texts)
        Xva_sp = vec.transform(val_texts)
        vecs = (vec,)
    else:
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=60000, sublinear_tf=True, dtype=np.float64)
        vw = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, max_features=40000, sublinear_tf=True, dtype=np.float64)
        Xtr_sp = sparse.hstack([vc.fit_transform(train_texts), vw.fit_transform(train_texts)], format="csr")
        Xva_sp = sparse.hstack([vc.transform(val_texts), vw.transform(val_texts)], format="csr")
        vecs = (vc, vw)
    svd = TruncatedSVD(n_components=min(svd_dim, Xtr_sp.shape[1] - 1), random_state=seed)
    sc = StandardScaler()
    Xtr = sc.fit_transform(svd.fit_transform(Xtr_sp))
    Xva = sc.transform(svd.transform(Xva_sp))
    Xtr = Xtr / np.maximum(np.linalg.norm(Xtr, axis=1, keepdims=True), 1e-8)
    Xva = Xva / np.maximum(np.linalg.norm(Xva, axis=1, keepdims=True), 1e-8)
    return Xtr, Xva, (vecs, svd, sc)


def _transform_tfidf_svd(texts: list[str], state: Any, *, is_style_tokens: bool = False) -> np.ndarray:
    vecs, svd, sc = state
    if is_style_tokens:
        Xsp = vecs[0].transform(texts)
    else:
        Xsp = sparse.hstack([vecs[0].transform(texts), vecs[1].transform(texts)], format="csr")
    X = sc.transform(svd.transform(Xsp))
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)


def run_track_c(
    root: pathlib.Path = pathlib.Path("."),
    *,
    svd_dim: int = 320,
    n_prototypes_per_class: int = 3,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = verify_r06_split_and_load_datasets(root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    p_7g, group_probs = load_baseline_7group_oof(root)
    p_b03 = group_probs["G1_lexical"]

    variants = (
        "C1_raw_only_ctrl",
        "C1_random_mask_ctrl",
        "C1_decontented_style_only",
        "C1_raw_plus_decontented_multiview",
        "C2_patch_multiprototype_shrinkage",
    )
    stress_variants = (
        "C3_stress_raw_only",
        "C3_stress_decontented_style",
        "C3_stress_multiview",
    )
    oof_probs: dict[str, np.ndarray] = {v: np.zeros((len(dev), NUM_CLASSES), dtype=np.float64) for v in variants + stress_variants}
    dev_id_to_pos = {str(rid): pos for pos, rid in enumerate(dev["id"].astype(str))}
    fold_mask_rates: list[float] = []

    for fold in range(5):
        f_start = time.perf_counter()
        train_df, val_df = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=True)
        val_positions = [dev_id_to_pos[str(rid)] for rid in val_df["id"].astype(str)]
        y_tr = np.asarray([LABEL_TO_IDX[m] for m in train_df["model"]], dtype=np.int64)
        sw_tr = compute_d2_class_weights(train_df["model"].tolist(), train_df["source_group"].tolist())
        pkeys_tr = train_df["prompt_key"].tolist()
        src_tr = train_df["source_group"].tolist()

        raw_tr = train_df["text"].tolist()
        raw_va = val_df["text"].tolist()
        stress_va = [format_stress_normalize(t) for t in raw_va]

        # Compute exact content masking rate strictly on training fold k
        mrate = _compute_content_mask_rate(raw_tr)
        fold_mask_rates.append(mrate)

        style_tr = [transform_decontented_style_view(t) for t in raw_tr]
        style_va = [transform_decontented_style_view(t) for t in raw_va]
        style_va_stress = [transform_decontented_style_view(t) for t in stress_va]

        rmask_tr = [transform_random_mask_control(t, mask_rate=mrate, seed=seed + fold) for t in raw_tr]
        rmask_va = [transform_random_mask_control(t, mask_rate=mrate, seed=seed + fold) for t in raw_va]

        # 1. Raw-only control
        Xraw_tr, Xraw_va, st_raw = _fit_tfidf_svd(raw_tr, raw_va, svd_dim=svd_dim, seed=seed + fold, is_style_tokens=False)
        Xraw_va_stress = _transform_tfidf_svd(stress_va, st_raw, is_style_tokens=False)
        w_raw = fit_prompt_nuisance_whitener(Xraw_tr, pkeys_tr, y_tr, src_tr, num_classes=NUM_CLASSES, lambda_prompt=6.0, lambda_ridge=0.08, l2_normalize=True)
        c_raw = fit_matched_pairwise_fe_linear(w_raw.transform(Xraw_tr), y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=0.50, l2_reg=2e-3, max_iter=300)
        oof_probs["C1_raw_only_ctrl"][val_positions] = c_raw.predict_proba(w_raw.transform(Xraw_va))
        oof_probs["C3_stress_raw_only"][val_positions] = c_raw.predict_proba(w_raw.transform(Xraw_va_stress))

        # 2. Random-mask control (exact same masking rate)
        Xrm_tr, Xrm_va, _ = _fit_tfidf_svd(rmask_tr, rmask_va, svd_dim=svd_dim, seed=seed + fold, is_style_tokens=True)
        w_rm = fit_prompt_nuisance_whitener(Xrm_tr, pkeys_tr, y_tr, src_tr, num_classes=NUM_CLASSES, lambda_prompt=6.0, lambda_ridge=0.08, l2_normalize=True)
        c_rm = fit_matched_pairwise_fe_linear(w_rm.transform(Xrm_tr), y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=0.50, l2_reg=2e-3, max_iter=300)
        oof_probs["C1_random_mask_ctrl"][val_positions] = c_rm.predict_proba(w_rm.transform(Xrm_va))

        # 3. De-contented style view + dense stylometry (100% content-word masked!)
        Xst_tr, Xst_va, st_style = _fit_tfidf_svd(style_tr, style_va, svd_dim=svd_dim, seed=seed + fold, is_style_tokens=True)
        Xst_va_stress = _transform_tfidf_svd(style_va_stress, st_style, is_style_tokens=True)
        sc_sty = StandardScaler()
        Xd_tr = sc_sty.fit_transform(extract_stylometry_matrix(raw_tr)[0])
        Xd_va = sc_sty.transform(extract_stylometry_matrix(raw_va)[0])
        Xd_va_stress = sc_sty.transform(extract_stylometry_matrix(stress_va)[0])
        Xd_tr = Xd_tr / np.maximum(np.linalg.norm(Xd_tr, axis=1, keepdims=True), 1e-8)
        Xd_va = Xd_va / np.maximum(np.linalg.norm(Xd_va, axis=1, keepdims=True), 1e-8)
        Xd_va_stress = Xd_va_stress / np.maximum(np.linalg.norm(Xd_va_stress, axis=1, keepdims=True), 1e-8)

        Xso_tr = np.hstack([Xst_tr, Xd_tr])
        Xso_va = np.hstack([Xst_va, Xd_va])
        Xso_va_stress = np.hstack([Xst_va_stress, Xd_va_stress])
        w_so = fit_prompt_nuisance_whitener(Xso_tr, pkeys_tr, y_tr, src_tr, num_classes=NUM_CLASSES, lambda_prompt=6.0, lambda_ridge=0.08, l2_normalize=True)
        c_so = fit_matched_pairwise_fe_linear(w_so.transform(Xso_tr), y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=0.50, l2_reg=2e-3, max_iter=300)
        oof_probs["C1_decontented_style_only"][val_positions] = c_so.predict_proba(w_so.transform(Xso_va))
        oof_probs["C3_stress_decontented_style"][val_positions] = c_so.predict_proba(w_so.transform(Xso_va_stress))

        # 4. Joint Multi-view (raw + decontented style + dense stylometry)
        Xmv_tr = np.hstack([Xraw_tr, Xst_tr, Xd_tr])
        Xmv_va = np.hstack([Xraw_va, Xst_va, Xd_va])
        Xmv_va_stress = np.hstack([Xraw_va_stress, Xst_va_stress, Xd_va_stress])
        w_mv = fit_prompt_nuisance_whitener(Xmv_tr, pkeys_tr, y_tr, src_tr, num_classes=NUM_CLASSES, lambda_prompt=6.0, lambda_ridge=0.08, l2_normalize=True)
        c_mv = fit_matched_pairwise_fe_linear(w_mv.transform(Xmv_tr), y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=0.50, l2_reg=2e-3, max_iter=300)
        oof_probs["C1_raw_plus_decontented_multiview"][val_positions] = c_mv.predict_proba(w_mv.transform(Xmv_va))
        oof_probs["C3_stress_multiview"][val_positions] = c_mv.predict_proba(w_mv.transform(Xmv_va_stress))

        # 5. C2: Sentence-patch late-interaction multi-prototype shrinkage classifier (in prompt-whitened style space!)
        # Embed all training passages -> whitened space Z_mv_tr -> fit K prototypes per class with D2 sample weights!
        Z_mv_tr = w_mv.transform(Xmv_tr)
        protos = np.zeros((NUM_CLASSES, n_prototypes_per_class, Z_mv_tr.shape[1]), dtype=np.float64)
        for cls_i in range(NUM_CLASSES):
            cmask = y_tr == cls_i
            km = KMeans(n_clusters=n_prototypes_per_class, n_init=5, random_state=seed + 17 * fold + cls_i)
            km.fit(Z_mv_tr[cmask], sample_weight=sw_tr[cmask])
            centers = km.cluster_centers_
            centers = centers / np.maximum(np.linalg.norm(centers, axis=1, keepdims=True), 1e-8)
            protos[cls_i] = centers

        # Late-interaction scoring on each validation passage independently using its 2-sentence patches + full passage
        val_proto_logits = np.zeros((len(raw_va), NUM_CLASSES), dtype=np.float64)
        tau_patch = 0.08
        for i_v, txt in enumerate(raw_va):
            patches = _split_passage_patches(txt)
            # Embed patches + full text via the exact same single-passage pipeline (zero prompt_id!)
            p_raw = _transform_tfidf_svd(patches, st_raw, is_style_tokens=False)
            p_st = _transform_tfidf_svd([transform_decontented_style_view(pt) for pt in patches], st_style, is_style_tokens=True)
            p_d = sc_sty.transform(extract_stylometry_matrix(patches)[0])
            p_d = p_d / np.maximum(np.linalg.norm(p_d, axis=1, keepdims=True), 1e-8)
            Z_patches = w_mv.transform(np.hstack([p_raw, p_st, p_d]))  # (n_patches, D)
            # Cosine similarity against (C, K, D) prototypes -> MaxSim over K prototypes, mean over patches
            # sims: (n_patches, C, K)
            sims = np.einsum("pd,ckd->pck", Z_patches, protos)
            max_sim_per_patch = sims.max(axis=2)  # (n_patches, C)
            # Combine full-passage similarity (0.5) + patch late-interaction mean MaxSim (0.5)
            z_full = w_mv.transform(Xmv_va[i_v : i_v + 1])[0]
            full_sim = np.einsum("d,ckd->ck", z_full, protos).max(axis=1)  # (C,)
            val_proto_logits[i_v] = (0.5 * full_sim + 0.5 * max_sim_per_patch.mean(axis=0)) / tau_patch

        val_proto_logits -= val_proto_logits.max(axis=1, keepdims=True)
        e_p = np.exp(val_proto_logits)
        oof_probs["C2_patch_multiprototype_shrinkage"][val_positions] = e_p / e_p.sum(axis=1, keepdims=True)

        print(f"[Track C fold {fold}] {time.perf_counter()-f_start:.1f}s | mask_rate={mrate:.3f}", flush=True)

    summary: dict[str, Any] = {
        "experiment_id": "R07_C_decontented_style_and_prototypes",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "mean_content_mask_rate": float(np.mean(fold_mask_rates)),
        "results": {},
        "blends_with_7g": {},
        "format_stress_drops": {},
        **scope_metadata(),
    }
    g7_list = [group_probs[g] for g in sorted(group_probs)]
    p_rm = oof_probs["C1_random_mask_ctrl"]
    p_raw_ctrl = oof_probs["C1_raw_only_ctrl"]

    for vname in variants + stress_variants:
        pv = oof_probs[vname]
        ev = evaluate_oof_probabilities(dev, pv, name=vname)
        ev["bootstrap_vs_B03_D2"] = paired_prompt_cluster_bootstrap(dev, pv, p_b03)
        ev["bootstrap_vs_random_mask"] = paired_prompt_cluster_bootstrap(dev, pv, p_rm)
        ev["bootstrap_vs_raw_ctrl"] = paired_prompt_cluster_bootstrap(dev, pv, p_raw_ctrl)
        save_oof_and_manifest(root / "runs/NTL-R07/C" / vname, dev, pv, experiment_id=vname, metrics=ev)
        summary["results"][vname] = {
            "ba": ev["balanced_accuracy_18"],
            "macro_f1": ev["macro_f1"],
            "ll": ev["multi_class_log_loss"],
            "family_hits": ev["family_hits"],
            "within_family_errors": ev["within_family_errors"],
            "cross_family_errors": ev["cross_family_errors"],
            "glm53_rec": ev["per_class_recall"]["glm-5.3"],
            "glm53f_rec": ev["per_class_recall"]["glm-5.3-flash"],
            "kimi_rec": ev["per_class_recall"]["kimi-k3"],
        }
        if vname in variants:
            p_blend = logpool_probs(g7_list + [pv])
            ev_b = evaluate_oof_probabilities(dev, p_blend, name=f"7g_plus_{vname}")
            ev_b["bootstrap_vs_7g"] = paired_prompt_cluster_bootstrap(dev, p_blend, p_7g)
            summary["blends_with_7g"][vname] = {
                "ba": ev_b["balanced_accuracy_18"],
                "macro_f1": ev_b["macro_f1"],
                "ll": ev_b["multi_class_log_loss"],
                "bootstrap_vs_7g": ev_b["bootstrap_vs_7g"],
            }
            print(
                f"  [TRACK C {vname:34s}] BA={ev['balanced_accuracy_18']:.6f} LL={ev['multi_class_log_loss']:.6f} "
                f"(+7g: BA={ev_b['balanced_accuracy_18']:.6f} dBA={ev_b['bootstrap_vs_7g']['observed_delta_ba']:+.6f})",
                flush=True,
            )

    # Quantify format-stress drop
    for orig, st in [
        ("C1_raw_only_ctrl", "C3_stress_raw_only"),
        ("C1_decontented_style_only", "C3_stress_decontented_style"),
        ("C1_raw_plus_decontented_multiview", "C3_stress_multiview"),
    ]:
        drop = summary["results"][st]["ba"] - summary["results"][orig]["ba"]
        summary["format_stress_drops"][orig] = {
            "orig_ba": summary["results"][orig]["ba"],
            "stress_ba": summary["results"][st]["ba"],
            "delta_ba": round(drop, 6),
        }
        print(f"  [FORMAT STRESS {orig:34s}] {summary['results'][orig]['ba']:.4f} -> {summary['results'][st]['ba']:.4f} (dBA={drop:+.4f})", flush=True)

    (root / "research/NTL-R07/track_c_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    args = parser.parse_args()
    run_track_c(root=args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
