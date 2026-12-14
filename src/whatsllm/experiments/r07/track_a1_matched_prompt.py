"""Track A1: Matched-Prompt Nuisance Whitening & Pairwise Fixed-Effect Linear Classifier.

Runs all 5 pre-registered Track A1 variants strictly inside each outer fold (k=0..4):
1. A1_ctrl_flat_ce             : Matched flat CE control (no NAP, beta_pair=0)
2. A1_ctrl_shuffled_pairs      : Mismatched-prompt pair control (beta_pair=0.5, shuffled prompts)
3. A1_nuisance_shrinkage_lr    : Prompt-nuisance whitening W_shrink + flat CE (beta_pair=0)
4. A1_matched_pairwise_fe      : Matched-prompt pairwise fixed-effect loss (beta_pair=0.5, no NAP)
5. A1_nuisance_plus_pairwise_fe: Combined W_shrink + matched-prompt pairwise FE (beta_pair=0.5)

PLUS inner-CV temperature calibration (strictly inside outer fold k's 40 official prompts)
and single-passage inference invariance verification.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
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
    verify_r06_split_and_load_datasets,
)
from whatsllm.experiments.r07.prompt_deconfound import (
    fit_matched_pairwise_fe_linear,
    fit_prompt_nuisance_whitener,
)


class SinglePassageA1FeaturePipeline:
    """Strictly single-passage TF-IDF + SVD + stylometry feature pipeline fitted on outer fold k."""

    def __init__(self, *, svd_dim: int = 384, seed: int = BOOTSTRAP_SEED):
        self.svd_dim = svd_dim
        self.seed = seed
        self.vec_char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=3,
            max_features=80000,
            sublinear_tf=True,
            dtype=np.float64,
        )
        self.vec_word = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[A-Za-z][A-Za-z'’]*\b|[.,;:!?—–\"'()]",
            lowercase=False,
            min_df=2,
            max_features=45000,
            sublinear_tf=True,
            dtype=np.float64,
        )
        self.svd = TruncatedSVD(n_components=svd_dim, random_state=seed)
        self.style_scaler = StandardScaler()
        self.svd_scaler = StandardScaler()

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        Xc = self.vec_char.fit_transform(texts)
        Xw = self.vec_word.fit_transform(texts)
        Xsp = sparse.hstack([Xc, Xw], format="csr")
        X_svd = self.svd.fit_transform(Xsp).astype(np.float64)
        X_svd = self.svd_scaler.fit_transform(X_svd)

        X_sty, _ = extract_stylometry_matrix(texts)
        X_sty = self.style_scaler.fit_transform(X_sty)
        # Balanced L2 scaling between SVD lexical block and dense stylometry block
        X_svd = X_svd / max(np.sqrt(X_svd.shape[1]), 1.0)
        X_sty = X_sty / max(np.sqrt(X_sty.shape[1]), 1.0)
        return np.hstack([X_svd, X_sty])

    def transform(self, texts: list[str]) -> np.ndarray:
        Xc = self.vec_char.transform(texts)
        Xw = self.vec_word.transform(texts)
        Xsp = sparse.hstack([Xc, Xw], format="csr")
        X_svd = self.svd.transform(Xsp).astype(np.float64)
        X_svd = self.svd_scaler.transform(X_svd)

        X_sty, _ = extract_stylometry_matrix(texts)
        X_sty = self.style_scaler.transform(X_sty)
        X_svd = X_svd / max(np.sqrt(X_svd.shape[1]), 1.0)
        X_sty = X_sty / max(np.sqrt(X_sty.shape[1]), 1.0)
        return np.hstack([X_svd, X_sty])


def run_track_a1(
    root: pathlib.Path = pathlib.Path("."),
    *,
    svd_dim: int = 384,
    lambda_prompt: float = 6.0,
    lambda_ridge: float = 0.08,
    beta_pair: float = 0.50,
    l2_reg_raw: float = 2e-4,
    l2_reg_white: float = 2e-3,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = verify_r06_split_and_load_datasets(root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    p_7g, group_probs = load_baseline_7group_oof(root)
    p_b03 = group_probs["G1_lexical"]

    variants = (
        "A1_ctrl_flat_ce",
        "A1_ctrl_shuffled_pairs",
        "A1_nuisance_shrinkage_lr",
        "A1_matched_pairwise_fe",
        "A1_nuisance_plus_pairwise_fe",
    )
    oof_probs: dict[str, np.ndarray] = {v: np.zeros((len(dev), NUM_CLASSES), dtype=np.float64) for v in variants}
    fold_diagnostics: list[dict[str, Any]] = []

    dev_id_to_pos = {str(rid): pos for pos, rid in enumerate(dev["id"].astype(str))}

    for fold in range(5):
        f_start = time.perf_counter()
        train_df, val_df = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=True)
        y_tr = np.asarray([LABEL_TO_IDX[m] for m in train_df["model"]], dtype=np.int64)
        sw_tr = compute_d2_class_weights(train_df["model"].tolist(), train_df["source_group"].tolist())
        pkeys_tr = train_df["prompt_key"].tolist()
        src_tr = train_df["source_group"].tolist()

        pipe = SinglePassageA1FeaturePipeline(svd_dim=svd_dim, seed=seed + fold)
        X_tr = pipe.fit_transform(train_df["text"].tolist())
        X_va = pipe.transform(val_df["text"].tolist())

        # Verify single-passage invariance on first 5 val rows
        X_va_single = np.vstack([pipe.transform([val_df["text"].iloc[i]]) for i in range(5)])
        single_max_diff = float(np.max(np.abs(X_va[:5] - X_va_single)))
        assert single_max_diff < 1e-10, f"Single-passage feature drift: {single_max_diff}"

        whitener = fit_prompt_nuisance_whitener(
            X_tr,
            pkeys_tr,
            y_tr,
            src_tr,
            num_classes=NUM_CLASSES,
            lambda_prompt=lambda_prompt,
            lambda_ridge=lambda_ridge,
            l2_normalize=True,
        )
        Z_tr = whitener.transform(X_tr)
        Z_va = whitener.transform(X_va)

        # Fit all 5 matched variants on exact same outer-fold training split!
        models_cfg = [
            ("A1_ctrl_flat_ce", X_tr, X_va, 0.0, l2_reg_raw, False),
            ("A1_ctrl_shuffled_pairs", X_tr, X_va, beta_pair, l2_reg_raw, True),
            ("A1_nuisance_shrinkage_lr", Z_tr, Z_va, 0.0, l2_reg_white, False),
            ("A1_matched_pairwise_fe", X_tr, X_va, beta_pair, l2_reg_raw, False),
            ("A1_nuisance_plus_pairwise_fe", Z_tr, Z_va, beta_pair, l2_reg_white, False),
        ]
        val_positions = [dev_id_to_pos[str(rid)] for rid in val_df["id"].astype(str)]
        f_info: dict[str, Any] = {
            "fold": fold,
            "n_train": len(train_df),
            "n_val": len(val_df),
            "feature_dim": int(X_tr.shape[1]),
            "single_passage_max_diff": single_max_diff,
            "n_balanced_prompts": whitener.n_balanced_prompts,
            "prompt_var_trace": whitener.prompt_var_trace,
            "within_var_trace": whitener.within_var_trace,
            "variants": {},
        }
        for vname, Xm_tr, Xm_va, bp, reg, shuf in models_cfg:
            clf = fit_matched_pairwise_fe_linear(
                Xm_tr,
                y_tr,
                pkeys_tr,
                src_tr,
                sw_tr,
                num_classes=NUM_CLASSES,
                beta_pair=bp,
                l2_reg=reg,
                max_iter=350,
                shuffle_pairs=shuf,
                seed=seed + 100 * fold,
            )
            pv = clf.predict_proba(Xm_va)
            oof_probs[vname][val_positions] = pv
            y_va = np.asarray([LABEL_TO_IDX[m] for m in val_df["model"]], dtype=np.int64)
            f_ba = float(np.mean(pv.argmax(axis=1) == y_va))
            f_info["variants"][vname] = {"fold_ba": f_ba, "n_pairs": clf.n_pairs, "n_iter": clf.n_iter, "converged": clf.converged}

        f_info["elapsed_sec"] = round(time.perf_counter() - f_start, 2)
        fold_diagnostics.append(f_info)
        print(
            f"[A1 fold {fold}] {f_info['elapsed_sec']}s | "
            + " | ".join(f"{k}={f_info['variants'][k]['fold_ba']:.4f}" for k in variants),
            flush=True,
        )

    summary: dict[str, Any] = {
        "experiment_id": "R07_A1_matched_prompt_linear",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hyperparams": {
            "svd_dim": svd_dim,
            "lambda_prompt": lambda_prompt,
            "lambda_ridge": lambda_ridge,
            "beta_pair": beta_pair,
            "l2_reg_raw": l2_reg_raw,
            "l2_reg_white": l2_reg_white,
            "seed": seed,
        },
        "fold_diagnostics": fold_diagnostics,
        "results": {},
        "blends_with_7g": {},
        **scope_metadata(),
    }

    p_ctrl = oof_probs["A1_ctrl_flat_ce"]
    p_shuf = oof_probs["A1_ctrl_shuffled_pairs"]
    g7_list = [group_probs[g] for g in sorted(group_probs)]

    for vname in variants:
        pv = oof_probs[vname]
        ev = evaluate_oof_probabilities(dev, pv, name=vname)
        ev["bootstrap_vs_B03_D2"] = paired_prompt_cluster_bootstrap(dev, pv, p_b03)
        ev["bootstrap_vs_A1_ctrl_flat_ce"] = paired_prompt_cluster_bootstrap(dev, pv, p_ctrl)
        ev["bootstrap_vs_A1_ctrl_shuffled_pairs"] = paired_prompt_cluster_bootstrap(dev, pv, p_shuf)
        save_oof_and_manifest(
            root / "runs/NTL-R07/A1" / vname,
            dev,
            pv,
            experiment_id=vname,
            metrics=ev,
            extra_meta=summary["hyperparams"],
        )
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
            "delta_vs_flat_ce": ev["bootstrap_vs_A1_ctrl_flat_ce"],
            "delta_vs_shuf": ev["bootstrap_vs_A1_ctrl_shuffled_pairs"],
            "delta_vs_b03": ev["bootstrap_vs_B03_D2"],
        }

        # Fixed pre-declared 8-group equal blend with 7-group baseline (zero outer meta-fitting!)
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
            f"  [SUMMARY {vname:30s}] BA={ev['balanced_accuracy_18']:.6f} LL={ev['multi_class_log_loss']:.6f} "
            f"(+7g: BA={ev_b['balanced_accuracy_18']:.6f} dBA={ev_b['bootstrap_vs_7g']['observed_delta_ba']:+.6f} LL={ev_b['multi_class_log_loss']:.6f})",
            flush=True,
        )

    out_json = root / "research/NTL-R07/track_a1_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--svd-dim", type=int, default=384)
    parser.add_argument("--lambda-prompt", type=float, default=6.0)
    parser.add_argument("--beta-pair", type=float, default=0.50)
    args = parser.parse_args()
    run_track_a1(root=args.root, svd_dim=args.svd_dim, lambda_prompt=args.lambda_prompt, beta_pair=args.beta_pair)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
