"""Track A1b: Exact High-Dimensional Sparse Prompt-Centered Conditional Fixed-Effect (PC-CFE) Attribution.

Mathematical innovation:
For ANY sparse feature matrix X (e.g. 200,000+ char/word/style n-grams + dense stylometry)
and linear classifier s_c(x) = w_c^T x + b_c:
  1. Compute raw scores U = X W^T in O(nnz) sparse matrix multiply.
  2. Within each training prompt group p with present classes C_p, subtract prompt mean:
        U_tilde[p, g, c] = U[p, g, c] - mean_{h in p}(U[p, h, c]) = w_c^T (x_{p,g} - x_bar_p)
     which CANCELS the 33.6x-48.3x topic/prompt nuisance component a_p IDENTICALLY across ALL
     200,000 sparse features without SVD truncation or densification!
  3. On incomplete P2 prompt groups (missing OpenAI), compute conditional Cross-Entropy ONLY
     over present classes c in C_p so absent OpenAI classes receive EXACT ZERO gradient bias!
  4. Exact analytic gradient via symmetric group-centering projection:
        dL/dW = G_tilde^T X   where G_tilde[p, g, c] = G[p, g, c] - mean_{h in p}(G[p, h, c]).
  5. Inference on ONE single independent passage x requires ONLY s_c(x) = w_c^T x + b_c
     (ZERO prompt_id, ZERO test-time centering, exact single-passage invariance!).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import logsumexp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from whatsllm.experiments.r07.common import (
    BOOTSTRAP_SEED,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
    extract_stylometry_matrix,
    load_baseline_7group_oof,
    logpool_probs,
    paired_prompt_cluster_bootstrap,
    save_oof_and_manifest,
    scope_metadata,
    transform_decontented_style_view,
    verify_r06_split_and_load_datasets,
)


def build_prompt_group_structure(
    y_idx: np.ndarray,
    prompt_keys: Sequence[str],
    *,
    num_classes: int = NUM_CLASSES,
    shuffle_groups: bool = False,
    seed: int = BOOTSTRAP_SEED,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of (row_indices, present_class_indices) for each prompt group with >= 2 classes.

    If shuffle_groups=True (matched falsification control), randomly reassigns rows of each
    class across fake groups of identical size/class composition so prompt a_p does NOT cancel!
    """
    n = len(y_idx)
    pkeys = np.asarray(prompt_keys, dtype=object)
    groups: dict[str, list[int]] = {}
    for i, pk in enumerate(pkeys):
        groups.setdefault(str(pk), []).append(i)

    raw_groups = [np.asarray(idxs, dtype=np.int64) for idxs in groups.values() if len(idxs) >= 2]
    if shuffle_groups:
        rng = np.random.default_rng(seed)
        # Permute row indices strictly WITHIN each class so group class-sets stay identical
        # while prompt membership is randomized!
        perm_map = np.arange(n, dtype=np.int64)
        for c in range(num_classes):
            c_idxs = np.flatnonzero(y_idx == c)
            if len(c_idxs) > 1:
                perm_map[c_idxs] = rng.permutation(c_idxs)
        raw_groups = [perm_map[g] for g in raw_groups]

    structured: list[tuple[np.ndarray, np.ndarray]] = []
    for g in raw_groups:
        present_cls = np.unique(y_idx[g])
        if len(present_cls) >= 2:
            structured.append((g, present_cls))
    return structured


def pccfe_sparse_loss_and_grad(
    params: np.ndarray,
    X: sparse.csr_matrix,
    y_idx: np.ndarray,
    sample_weights: np.ndarray,
    prompt_groups: list[tuple[np.ndarray, np.ndarray]],
    *,
    num_classes: int,
    beta_pccfe: float,
    l2_reg: float,
) -> tuple[float, np.ndarray]:
    """Exact convex loss & O(nnz) analytic gradient for (1-beta)*CE(raw) + beta*PC-CFE(prompt-centered) + 0.5*l2*||W||^2."""
    n, d = X.shape
    W = params[: num_classes * d].reshape(num_classes, d)
    b = params[num_classes * d :]

    sw = sample_weights / max(float(sample_weights.sum()), 1e-12)
    U = np.asarray(X @ W.T, dtype=np.float64)  # (n, C), pure linear term without b

    # 1. Raw single-passage Cross-Entropy
    logits_raw = U + b[None, :]
    lse_raw = logsumexp(logits_raw, axis=1)
    logp_raw = logits_raw - lse_raw[:, None]
    ce_raw = -float(np.sum(sw * logp_raw[np.arange(n), y_idx]))
    G_raw = np.exp(logp_raw)
    G_raw[np.arange(n), y_idx] -= 1.0
    G_raw *= sw[:, None]
    grad_b_raw = G_raw.sum(axis=0)

    # 2. Prompt-Centered Conditional Fixed-Effect Cross-Entropy (restricted to present classes C_p!)
    loss_pc = 0.0
    G_pc_proj = np.zeros((n, num_classes), dtype=np.float64)
    grad_b_pc = np.zeros(num_classes, dtype=np.float64)

    if beta_pccfe > 0.0 and prompt_groups:
        # Normalize weights across rows participating in prompt groups
        total_grp_sw = sum(float(sw[g].sum()) for g, _ in prompt_groups)
        inv_grp_sw = 1.0 / max(total_grp_sw, 1e-12)
        for g_rows, present_cls in prompt_groups:
            # Extract (|g|, |C_p|) linear scores
            Ug = U[np.ix_(g_rows, present_cls)]
            # Exact prompt centering across rows in group p -> cancels a_p identically!
            Ug_cent = Ug - Ug.mean(axis=0, keepdims=True)
            logits_g = Ug_cent + b[present_cls][None, :]
            lse_g = logsumexp(logits_g, axis=1)
            logp_g = logits_g - lse_g[:, None]

            # Map true class y_idx[g_rows] into local column index inside present_cls
            y_local = np.searchsorted(present_cls, y_idx[g_rows])
            w_g = sw[g_rows] * inv_grp_sw
            loss_pc -= float(np.sum(w_g * logp_g[np.arange(len(g_rows)), y_local]))

            Gg = np.exp(logp_g)
            Gg[np.arange(len(g_rows)), y_local] -= 1.0
            Gg *= w_g[:, None]

            grad_b_pc[present_cls] += Gg.sum(axis=0)
            # Symmetric chain-rule projection through group mean: G_tilde = G - mean_row(G)
            Gg_proj = Gg - Gg.mean(axis=0, keepdims=True)
            G_pc_proj[np.ix_(g_rows, present_cls)] += Gg_proj

    # Combine gradients in O(nnz) single sparse matmul!
    G_total = (1.0 - beta_pccfe) * G_raw + beta_pccfe * G_pc_proj
    grad_W = np.asarray(G_total.T @ X, dtype=np.float64) + l2_reg * W
    grad_b = (1.0 - beta_pccfe) * grad_b_raw + beta_pccfe * grad_b_pc

    total_loss = (1.0 - beta_pccfe) * ce_raw + beta_pccfe * loss_pc + 0.5 * l2_reg * float(np.sum(W * W))
    return total_loss, np.concatenate([grad_W.ravel(), grad_b])


def fit_pccfe_sparse_linear(
    X: sparse.csr_matrix,
    y_idx: np.ndarray,
    prompt_keys: Sequence[str],
    sample_weights: np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    beta_pccfe: float = 0.50,
    l2_reg: float = 2e-4,
    max_iter: int = 250,
    shuffle_groups: bool = False,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    prompt_groups = build_prompt_group_structure(
        y_idx, prompt_keys, num_classes=num_classes, shuffle_groups=shuffle_groups, seed=seed,
    )
    d = X.shape[1]
    init = np.zeros(num_classes * d + num_classes, dtype=np.float64)

    def _obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        return pccfe_sparse_loss_and_grad(
            p, X, y_idx, sample_weights, prompt_groups,
            num_classes=num_classes, beta_pccfe=beta_pccfe, l2_reg=l2_reg,
        )

    res = minimize(_obj, init, method="L-BFGS-B", jac=True, options={"maxiter": max_iter, "ftol": 1e-10, "gtol": 1e-6})
    W = res.x[: num_classes * d].reshape(num_classes, d)
    b = res.x[num_classes * d :]
    return W, b, {"converged": bool(res.success), "n_iter": int(res.nit), "n_groups": len(prompt_groups)}


def predict_proba_sparse(X: sparse.csr_matrix, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    logits = np.asarray(X @ W.T, dtype=np.float64) + b[None, :]
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def build_sparse_feature_views(
    train_texts: list[str],
    val_texts: list[str],
    *,
    include_decontented: bool = False,
) -> tuple[sparse.csr_matrix, sparse.csr_matrix]:
    """High-dimensional sparse char + word + punct + standardized dense stylometry (+ optional style view)."""
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, max_features=90000, sublinear_tf=True, dtype=np.float64)
    vw = TfidfVectorizer(
        analyzer="word", ngram_range=(1, 2),
        token_pattern=r"(?u)\b[A-Za-z][A-Za-z'’]*\b|[.,;:!?—–\"'()]",
        lowercase=False, min_df=2, max_features=50000, sublinear_tf=True, dtype=np.float64,
    )
    Xc_tr, Xc_va = vc.fit_transform(train_texts), vc.transform(val_texts)
    Xw_tr, Xw_va = vw.fit_transform(train_texts), vw.transform(val_texts)

    # Dense stylometry normalized to match unit TF-IDF block norm
    sc = StandardScaler()
    Xs_tr = sc.fit_transform(extract_stylometry_matrix(train_texts)[0])
    Xs_va = sc.transform(extract_stylometry_matrix(val_texts)[0])
    Xs_tr = Xs_tr / np.maximum(np.linalg.norm(Xs_tr, axis=1, keepdims=True), 1e-8)
    Xs_va = Xs_va / np.maximum(np.linalg.norm(Xs_va, axis=1, keepdims=True), 1e-8)

    tr_blocks = [Xc_tr, Xw_tr, sparse.csr_matrix(Xs_tr * 0.75)]
    va_blocks = [Xc_va, Xw_va, sparse.csr_matrix(Xs_va * 0.75)]

    if include_decontented:
        st_tr = [transform_decontented_style_view(t) for t in train_texts]
        st_va = [transform_decontented_style_view(t) for t in val_texts]
        vst = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), lowercase=False, min_df=2, max_features=50000, sublinear_tf=True, dtype=np.float64)
        tr_blocks.append(vst.fit_transform(st_tr) * 0.85)
        va_blocks.append(vst.transform(st_va) * 0.85)

    return sparse.hstack(tr_blocks, format="csr"), sparse.hstack(va_blocks, format="csr")


def run_track_a1b(root: pathlib.Path = pathlib.Path("."), *, l2_reg: float = 1.5e-4, seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = verify_r06_split_and_load_datasets(root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    p_7g, group_probs = load_baseline_7group_oof(root)
    p_b03 = group_probs["G1_lexical"]

    variants = (
        "A1b_ctrl_sparse_raw",
        "A1b_ctrl_sparse_rand_group",
        "A1b_sparse_pccfe_b050",
        "A1b_sparse_pccfe_b080",
        "A1b_sparse_pccfe_multiview_b065",
    )
    oof_probs: dict[str, np.ndarray] = {v: np.zeros((len(dev), NUM_CLASSES), dtype=np.float64) for v in variants}
    dev_id_to_pos = {str(rid): pos for pos, rid in enumerate(dev["id"].astype(str))}

    for fold in range(5):
        f0 = time.perf_counter()
        train_df, val_df = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=True)
        val_pos = [dev_id_to_pos[str(rid)] for rid in val_df["id"].astype(str)]
        y_tr = np.asarray([LABEL_TO_IDX[m] for m in train_df["model"]], dtype=np.int64)
        y_va = np.asarray([LABEL_TO_IDX[m] for m in val_df["model"]], dtype=np.int64)
        sw_tr = compute_d2_class_weights(train_df["model"].tolist(), train_df["source_group"].tolist())
        pk_tr = train_df["prompt_key"].tolist()

        X_tr, X_va = build_sparse_feature_views(train_df["text"].tolist(), val_df["text"].tolist(), include_decontented=False)
        Xmv_tr, Xmv_va = build_sparse_feature_views(train_df["text"].tolist(), val_df["text"].tolist(), include_decontented=True)

        cfgs = [
            ("A1b_ctrl_sparse_raw", X_tr, X_va, 0.0, False),
            ("A1b_ctrl_sparse_rand_group", X_tr, X_va, 0.50, True),
            ("A1b_sparse_pccfe_b050", X_tr, X_va, 0.50, False),
            ("A1b_sparse_pccfe_b080", X_tr, X_va, 0.80, False),
            ("A1b_sparse_pccfe_multiview_b065", Xmv_tr, Xmv_va, 0.65, False),
        ]
        f_bas = {}
        for vname, Xt, Xv, beta, shuf in cfgs:
            W, b, info = fit_pccfe_sparse_linear(Xt, y_tr, pk_tr, sw_tr, num_classes=NUM_CLASSES, beta_pccfe=beta, l2_reg=l2_reg, max_iter=250, shuffle_groups=shuf, seed=seed + fold)
            pv = predict_proba_sparse(Xv, W, b)
            oof_probs[vname][val_pos] = pv
            f_bas[vname] = float(np.mean(pv.argmax(axis=1) == y_va))
        print(f"[A1b fold {fold}] {time.perf_counter()-f0:.1f}s | dim={X_tr.shape[1]}/{Xmv_tr.shape[1]} | " + " | ".join(f"{k}={f_bas[k]:.4f}" for k in variants), flush=True)

    summary: dict[str, Any] = {
        "experiment_id": "R07_A1b_sparse_pccfe",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "results": {},
        "blends_with_7g": {},
        **scope_metadata(),
    }
    g7_list = [group_probs[g] for g in sorted(group_probs)]
    p_raw = oof_probs["A1b_ctrl_sparse_raw"]
    p_rnd = oof_probs["A1b_ctrl_sparse_rand_group"]

    for vname in variants:
        pv = oof_probs[vname]
        ev = evaluate_oof_probabilities(dev, pv, name=vname)
        ev["bootstrap_vs_B03_D2"] = paired_prompt_cluster_bootstrap(dev, pv, p_b03)
        ev["bootstrap_vs_raw"] = paired_prompt_cluster_bootstrap(dev, pv, p_raw)
        ev["bootstrap_vs_rand_group"] = paired_prompt_cluster_bootstrap(dev, pv, p_rnd)
        save_oof_and_manifest(root / "runs/NTL-R07/A1b" / vname, dev, pv, experiment_id=vname, metrics=ev)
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
            "bootstrap_vs_raw": ev["bootstrap_vs_raw"],
            "bootstrap_vs_rand_group": ev["bootstrap_vs_rand_group"],
            "bootstrap_vs_b03": ev["bootstrap_vs_B03_D2"],
        }
        p_blend = logpool_probs(g7_list + [pv])
        ev_b = evaluate_oof_probabilities(dev, p_blend, name=f"7g_plus_{vname}")
        ev_b["bootstrap_vs_7g"] = paired_prompt_cluster_bootstrap(dev, p_blend, p_7g)
        summary["blends_with_7g"][vname] = {
            "ba": ev_b["balanced_accuracy_18"],
            "macro_f1": ev_b["macro_f1"],
            "ll": ev_b["multi_class_log_loss"],
            "within_family_errors": ev_b["within_family_errors"],
            "cross_family_errors": ev_b["cross_family_errors"],
            "bootstrap_vs_7g": ev_b["bootstrap_vs_7g"],
        }
        print(
            f"  [A1b SUMMARY {vname:32s}] BA={ev['balanced_accuracy_18']:.6f} LL={ev['multi_class_log_loss']:.6f} "
            f"(dBA_vs_raw={ev['bootstrap_vs_raw']['observed_delta_ba']:+.6f}, +7g BA={ev_b['balanced_accuracy_18']:.6f} dBA={ev_b['bootstrap_vs_7g']['observed_delta_ba']:+.6f})",
            flush=True,
        )

    (root / "research/NTL-R07/track_a1b_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--l2-reg", type=float, default=1.5e-4)
    args = parser.parse_args()
    run_track_a1b(root=args.root, l2_reg=args.l2_reg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
