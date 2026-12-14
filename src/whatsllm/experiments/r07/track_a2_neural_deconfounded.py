"""Track A2: Prompt-Deconfounded & Hard-Negative SupCon on Frozen Multi-Backbone Embeddings.

Uses label-free, single-passage frozen multi-layer embeddings extracted on remote L40
(modernbert-large, deberta-v3-large, qwen3-8b-base, qwen3-14b-base). All PCA/whitening/
projection/classifier parameters fit strictly inside outer fold k (0..4).

Pre-registered variants:
1. A2_ctrl_flat_ce_frozen          : Flat CE on standardized PCA-fused frozen embeddings
2. A2_nuisance_shrinkage_frozen    : Prompt-nuisance whitening W_shrink + flat CE
3. A2_matched_pairwise_fe_frozen   : Prompt-nuisance whitening + matched-prompt pairwise FE
4. A2_ctrl_random_neg_supcon       : Projection MLP trained with CE + random-negative SupCon
5. A2_hardneg_supcon_plus_ce_frozen: Projection MLP trained with CE + cross-prompt pos / same-prompt hard-neg SupCon
Also records per-backbone ablations and quantitative prompt/source separability probes!
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from whatsllm.experiments.r07.common import (
    BOOTSTRAP_SEED,
    FAMILY_MAP,
    LABELS,
    LABEL_TO_IDX,
    NUM_CLASSES,
    build_outer_fold_splits,
    compute_d2_class_weights,
    evaluate_oof_probabilities,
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

FAMILY_TO_IDX = {f: i for i, f in enumerate(sorted(set(FAMILY_MAP.values())))}
CLASS_FAMILY_IDX = np.asarray([FAMILY_TO_IDX[FAMILY_MAP[l]] for l in LABELS], dtype=np.int64)


def load_aligned_frozen_embeddings(
    emb_dir: pathlib.Path,
    backbones: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    idx_df = pd.read_parquet(emb_dir / "row_index.parquet")
    id_to_row = {str(rid): i for i, rid in enumerate(idx_df["id"].astype(str))}
    mats: dict[str, np.ndarray] = {}
    for b in backbones:
        p = emb_dir / f"{b}.npy"
        if p.is_file():
            arr = np.load(p, allow_pickle=False)
            assert arr.shape[0] == len(idx_df) and np.isfinite(arr).all()
            mats[b] = arr.astype(np.float32)
    if not mats:
        raise FileNotFoundError(f"No frozen embedding .npy files found in {emb_dir}")
    return mats, id_to_row


def fit_fold_fused_embeddings(
    mats: dict[str, np.ndarray],
    tr_rows: np.ndarray,
    va_rows: np.ndarray,
    *,
    pca_dim_per_backbone: int = 256,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Fit per-backbone StandardScaler + PCA strictly on outer fold k training rows."""
    tr_blocks, va_blocks = [], []
    per_bb: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bname, arr in mats.items():
        Xtr_raw = arr[tr_rows].astype(np.float64)
        Xva_raw = arr[va_rows].astype(np.float64)
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(Xtr_raw)
        Xva_s = sc.transform(Xva_raw)
        dim = min(pca_dim_per_backbone, Xtr_s.shape[0] - 1, Xtr_s.shape[1])
        pca = PCA(n_components=dim, svd_solver="randomized", random_state=seed)
        Xtr_p = pca.fit_transform(Xtr_s)
        Xva_p = pca.transform(Xva_s)
        # L2-normalize each backbone block so larger backbones don't drown smaller ones
        Xtr_p = Xtr_p / np.maximum(np.linalg.norm(Xtr_p, axis=1, keepdims=True), 1e-8)
        Xva_p = Xva_p / np.maximum(np.linalg.norm(Xva_p, axis=1, keepdims=True), 1e-8)
        tr_blocks.append(Xtr_p)
        va_blocks.append(Xva_p)
        per_bb[bname] = (Xtr_p, Xva_p)
    return np.hstack(tr_blocks), np.hstack(va_blocks), per_bb


class SupConProjectionNet(nn.Module):
    """Lightweight single-passage projection MLP + linear classifier head."""

    def __init__(self, in_dim: int, hidden_dim: int = 384, proj_dim: int = 192, num_classes: int = 18, dropout: float = 0.25):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.proj = nn.Linear(hidden_dim, proj_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        z = F.normalize(self.proj(h), dim=-1)
        logits = self.head(h)
        return logits, z


def train_supcon_projection(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    pkeys_tr: list[str],
    sw_tr: np.ndarray,
    X_va: np.ndarray,
    *,
    hard_neg_mode: bool,
    epochs: int = 45,
    batch_size: int = 144,
    lr: float = 1.5e-3,
    weight_decay: float = 2e-2,
    supcon_weight: float = 0.35,
    temperature: float = 0.12,
    hard_prompt_mult: float = 3.0,
    hard_sibling_mult: float = 2.0,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Train CE + SupCon projection MLP; returns (val_probs, val_proj_embeddings)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Map prompt keys to integer IDs strictly within training fold
    uniq_p = {pk: i for i, pk in enumerate(sorted(set(pkeys_tr)))}
    p_ids = np.asarray([uniq_p[pk] for pk in pkeys_tr], dtype=np.int64)
    fam_ids = CLASS_FAMILY_IDX[y_tr]

    X_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    p_t = torch.tensor(p_ids, dtype=torch.long, device=device)
    f_t = torch.tensor(fam_ids, dtype=torch.long, device=device)
    w_t = torch.tensor(sw_tr / np.mean(sw_tr), dtype=torch.float32, device=device)

    net = SupConProjectionNet(X_tr.shape[1], hidden_dim=384, proj_dim=192, num_classes=NUM_CLASSES, dropout=0.25).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Group indices by prompt for structured batches when hard_neg_mode=True
    prompt_to_idxs: dict[int, np.ndarray] = {}
    for pid in range(len(uniq_p)):
        prompt_to_idxs[pid] = np.flatnonzero(p_ids == pid)
    all_pids = np.arange(len(uniq_p))
    rng = np.random.default_rng(seed)

    n = len(y_tr)
    net.train()
    for ep in range(epochs):
        if hard_neg_mode:
            # Sample whole prompt groups together (~8 prompts per batch = ~120-144 rows) so
            # every anchor sees BOTH cross-prompt same-author positives AND same-prompt different-author hard negatives!
            perm_p = rng.permutation(all_pids)
            batches = []
            cur: list[int] = []
            for pid in perm_p:
                cur.extend(prompt_to_idxs[int(pid)].tolist())
                if len(cur) >= batch_size:
                    batches.append(np.asarray(cur, dtype=np.int64))
                    cur = []
            if len(cur) >= 32:
                batches.append(np.asarray(cur, dtype=np.int64))
        else:
            perm = rng.permutation(n)
            batches = [perm[i : i + batch_size] for i in range(0, n, batch_size) if len(perm[i : i + batch_size]) >= 32]

        for b_idx in batches:
            idx_t = torch.tensor(b_idx, dtype=torch.long, device=device)
            xb, yb, pb, fb, wb = X_t[idx_t], y_t[idx_t], p_t[idx_t], f_t[idx_t], w_t[idx_t]
            logits, z = net(xb)

            ce_per = F.cross_entropy(logits, yb, reduction="none")
            loss_ce = (ce_per * wb).mean()

            # Supervised Contrastive loss
            B = xb.size(0)
            sim = torch.matmul(z, z.T) / temperature
            eye = torch.eye(B, dtype=torch.bool, device=device)
            sim = sim.masked_fill(eye, -1e9)

            same_cls = (yb.unsqueeze(0) == yb.unsqueeze(1)) & (~eye)
            same_prompt = (pb.unsqueeze(0) == pb.unsqueeze(1)) & (~eye)
            same_fam = (fb.unsqueeze(0) == fb.unsqueeze(1)) & (~eye)

            if hard_neg_mode:
                # Positives: same class from DIFFERENT prompt (cross-prompt author invariance!)
                pos_mask = same_cls & (~same_prompt)
                # Upweight hard negatives in denominator: same prompt (topic match, different author) & same family sibling
                neg_weight = torch.ones((B, B), dtype=torch.float32, device=device)
                neg_mask = ~same_cls & (~eye)
                neg_weight = torch.where(neg_mask & same_prompt, neg_weight * hard_prompt_mult, neg_weight)
                neg_weight = torch.where(neg_mask & same_fam, neg_weight * hard_sibling_mult, neg_weight)
                neg_weight = neg_weight.masked_fill(eye, 0.0)
            else:
                # Matched control: standard SupCon with uniform negative weighting
                pos_mask = same_cls
                neg_weight = (~eye).float()

            # Weighted log-softmax denominator
            sim_max = sim.max(dim=1, keepdim=True).values.detach()
            exp_sim = torch.exp(sim - sim_max) * neg_weight
            denom = torch.log(exp_sim.sum(dim=1, keepdim=True).clamp(min=1e-12)) + sim_max
            log_prob = sim - denom

            pos_counts = pos_mask.float().sum(dim=1)
            valid = pos_counts > 0
            if valid.any():
                supcon_per = -(log_prob * pos_mask.float()).sum(dim=1)[valid] / pos_counts[valid]
                loss_supcon = (supcon_per * wb[valid]).mean()
            else:
                loss_supcon = torch.tensor(0.0, device=device)

            loss = (1.0 - supcon_weight) * loss_ce + supcon_weight * loss_supcon
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    with torch.inference_mode():
        xv = torch.tensor(X_va, dtype=torch.float32, device=device)
        v_logits, v_z = net(xv)
        v_probs = F.softmax(v_logits, dim=-1).cpu().numpy().astype(np.float64)
        v_emb = v_z.cpu().numpy().astype(np.float64)
    return v_probs, v_emb


def measure_source_probe_auc(Z_tr: np.ndarray, src_tr: list[str], Z_va_off: np.ndarray, Z_tr_ext_sub: np.ndarray) -> float:
    """Measure how easily a linear probe separates official vs external source in representation space."""
    y_src = np.asarray([1 if s == "official" else 0 for s in src_tr], dtype=np.int64)
    clf = LogisticRegression(C=0.5, max_iter=300)
    clf.fit(Z_tr, y_src)
    X_eval = np.vstack([Z_va_off, Z_tr_ext_sub])
    y_eval = np.concatenate([np.ones(len(Z_va_off)), np.zeros(len(Z_tr_ext_sub))])
    p = clf.predict_proba(X_eval)[:, 1]
    return float(roc_auc_score(y_eval, p))


def run_track_a2(
    root: pathlib.Path = pathlib.Path("."),
    emb_dir: pathlib.Path = pathlib.Path("runs/NTL-R07/frozen_embeddings"),
    *,
    backbones: list[str] | None = None,
    pca_dim_per_backbone: int = 256,
    lambda_prompt: float = 6.0,
    lambda_ridge: float = 0.08,
    beta_pair: float = 0.50,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if backbones is None:
        backbones = ["modernbert-large", "deberta-v3-large", "qwen3-8b-base", "qwen3-14b-base"]

    data = verify_r06_split_and_load_datasets(root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    p_7g, group_probs = load_baseline_7group_oof(root)
    p_b03 = group_probs["G1_lexical"]

    mats, id_to_row = load_aligned_frozen_embeddings(emb_dir, backbones)
    active_backbones = sorted(mats.keys())
    print(f"[A2] Loaded frozen embeddings for {active_backbones}", flush=True)

    variants = (
        "A2_ctrl_flat_ce_frozen",
        "A2_nuisance_shrinkage_frozen",
        "A2_matched_pairwise_fe_frozen",
        "A2_ctrl_random_neg_supcon",
        "A2_hardneg_supcon_plus_ce_frozen",
    )
    bb_variants = tuple(f"A2_bb_{b.replace('-', '_')}_deconf" for b in active_backbones)
    all_variants = variants + bb_variants
    oof_probs: dict[str, np.ndarray] = {v: np.zeros((len(dev), NUM_CLASSES), dtype=np.float64) for v in all_variants}
    dev_id_to_pos = {str(rid): pos for pos, rid in enumerate(dev["id"].astype(str))}
    fold_diagnostics: list[dict[str, Any]] = []

    for fold in range(5):
        f_start = time.perf_counter()
        train_df, val_df = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=True)
        tr_rows = np.asarray([id_to_row[str(rid)] for rid in train_df["id"].astype(str)], dtype=np.int64)
        va_rows = np.asarray([id_to_row[str(rid)] for rid in val_df["id"].astype(str)], dtype=np.int64)
        val_positions = [dev_id_to_pos[str(rid)] for rid in val_df["id"].astype(str)]

        y_tr = np.asarray([LABEL_TO_IDX[m] for m in train_df["model"]], dtype=np.int64)
        y_va = np.asarray([LABEL_TO_IDX[m] for m in val_df["model"]], dtype=np.int64)
        sw_tr = compute_d2_class_weights(train_df["model"].tolist(), train_df["source_group"].tolist())
        pkeys_tr = train_df["prompt_key"].tolist()
        src_tr = train_df["source_group"].tolist()

        X_tr, X_va, per_bb = fit_fold_fused_embeddings(
            mats, tr_rows, va_rows, pca_dim_per_backbone=pca_dim_per_backbone, seed=seed + fold,
        )

        # Prompt-nuisance whitening on fused frozen neural embeddings!
        whitener = fit_prompt_nuisance_whitener(
            X_tr, pkeys_tr, y_tr, src_tr,
            num_classes=NUM_CLASSES, lambda_prompt=lambda_prompt, lambda_ridge=lambda_ridge, l2_normalize=True,
        )
        Z_tr = whitener.transform(X_tr)
        Z_va = whitener.transform(X_va)

        # Source separability diagnostics (raw vs nuisance-whitened)
        ext_mask = np.asarray([s != "official" for s in src_tr])
        ext_sub_idx = np.flatnonzero(ext_mask)[:180]
        src_auc_raw = measure_source_probe_auc(X_tr, src_tr, X_va, X_tr[ext_sub_idx])
        src_auc_white = measure_source_probe_auc(Z_tr, src_tr, Z_va, Z_tr[ext_sub_idx])

        # 1-3: Linear & Pairwise-FE variants
        clf_flat = fit_matched_pairwise_fe_linear(X_tr, y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=0.0, l2_reg=2e-4, max_iter=350)
        oof_probs["A2_ctrl_flat_ce_frozen"][val_positions] = clf_flat.predict_proba(X_va)

        clf_white = fit_matched_pairwise_fe_linear(Z_tr, y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=0.0, l2_reg=1.5e-3, max_iter=350)
        oof_probs["A2_nuisance_shrinkage_frozen"][val_positions] = clf_white.predict_proba(Z_va)

        clf_pair = fit_matched_pairwise_fe_linear(Z_tr, y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=beta_pair, l2_reg=1.5e-3, max_iter=350)
        oof_probs["A2_matched_pairwise_fe_frozen"][val_positions] = clf_pair.predict_proba(Z_va)

        # 4-5: SupCon Projection MLP (matched random-neg control vs same-prompt hard-neg SupCon on whitened embeddings)
        p_rand, _ = train_supcon_projection(Z_tr, y_tr, pkeys_tr, sw_tr, Z_va, hard_neg_mode=False, seed=seed + 10 * fold)
        oof_probs["A2_ctrl_random_neg_supcon"][val_positions] = p_rand

        p_hard, _ = train_supcon_projection(Z_tr, y_tr, pkeys_tr, sw_tr, Z_va, hard_neg_mode=True, seed=seed + 10 * fold)
        oof_probs["A2_hardneg_supcon_plus_ce_frozen"][val_positions] = p_hard

        # Per-backbone deconfounded ablations
        for bname, (Xb_tr, Xb_va) in per_bb.items():
            vkey = f"A2_bb_{bname.replace('-', '_')}_deconf"
            wb = fit_prompt_nuisance_whitener(Xb_tr, pkeys_tr, y_tr, src_tr, num_classes=NUM_CLASSES, lambda_prompt=lambda_prompt, lambda_ridge=lambda_ridge, l2_normalize=True)
            Zb_tr, Zb_va = wb.transform(Xb_tr), wb.transform(Xb_va)
            cb = fit_matched_pairwise_fe_linear(Zb_tr, y_tr, pkeys_tr, src_tr, sw_tr, num_classes=NUM_CLASSES, beta_pair=beta_pair, l2_reg=1.5e-3, max_iter=350)
            oof_probs[vkey][val_positions] = cb.predict_proba(Zb_va)

        f_bas = {v: float(np.mean(oof_probs[v][val_positions].argmax(axis=1) == y_va)) for v in all_variants}
        f_info = {
            "fold": fold,
            "elapsed_sec": round(time.perf_counter() - f_start, 2),
            "source_probe_auc_raw": round(src_auc_raw, 4),
            "source_probe_auc_whitened": round(src_auc_white, 4),
            "prompt_var_trace": whitener.prompt_var_trace,
            "within_var_trace": whitener.within_var_trace,
            "fold_ba": f_bas,
        }
        fold_diagnostics.append(f_info)
        print(
            f"[A2 fold {fold}] {f_info['elapsed_sec']}s | srcAUC raw={src_auc_raw:.3f}->white={src_auc_white:.3f} | "
            + " | ".join(f"{k}={f_bas[k]:.4f}" for k in variants),
            flush=True,
        )

    summary: dict[str, Any] = {
        "experiment_id": "R07_A2_frozen_llm_deconfounded",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "backbones": active_backbones,
        "fold_diagnostics": fold_diagnostics,
        "results": {},
        "blends_with_7g": {},
        **scope_metadata(),
    }

    p_ctrl = oof_probs["A2_ctrl_flat_ce_frozen"]
    p_rand_ctrl = oof_probs["A2_ctrl_random_neg_supcon"]
    g7_list = [group_probs[g] for g in sorted(group_probs)]

    for vname in all_variants:
        pv = oof_probs[vname]
        ev = evaluate_oof_probabilities(dev, pv, name=vname)
        ev["bootstrap_vs_B03_D2"] = paired_prompt_cluster_bootstrap(dev, pv, p_b03)
        ev["bootstrap_vs_A2_ctrl_flat_ce"] = paired_prompt_cluster_bootstrap(dev, pv, p_ctrl)
        ev["bootstrap_vs_A2_ctrl_random_neg"] = paired_prompt_cluster_bootstrap(dev, pv, p_rand_ctrl)
        save_oof_and_manifest(root / "runs/NTL-R07/A2" / vname, dev, pv, experiment_id=vname, metrics=ev)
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
            "delta_vs_flat_ce": ev["bootstrap_vs_A2_ctrl_flat_ce"],
            "delta_vs_b03": ev["bootstrap_vs_B03_D2"],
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
            f"  [SUMMARY {vname:34s}] BA={ev['balanced_accuracy_18']:.6f} LL={ev['multi_class_log_loss']:.6f} "
            f"(+7g: BA={ev_b['balanced_accuracy_18']:.6f} dBA={ev_b['bootstrap_vs_7g']['observed_delta_ba']:+.6f} LL={ev_b['multi_class_log_loss']:.6f})",
            flush=True,
        )

    out_json = root / "research/NTL-R07/track_a2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--emb-dir", type=pathlib.Path, default=pathlib.Path("runs/NTL-R07/frozen_embeddings"))
    parser.add_argument("--pca-dim", type=int, default=256)
    args = parser.parse_args()
    run_track_a2(root=args.root, emb_dir=args.emb_dir, pca_dim_per_backbone=args.pca_dim)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
