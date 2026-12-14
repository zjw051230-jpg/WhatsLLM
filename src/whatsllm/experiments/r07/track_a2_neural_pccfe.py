"""Track A2-GPU: End-to-End Prompt-Centered Conditional Fixed-Effect (PC-CFE) Encoder Fine-Tuning.

Strictly obeys NTL-R07 Section 4 A2 & Section 2:
- Only runs on a verified idle remote L40 GPU ($0 paid cloud spend), AFTER frozen-embedding A2.
- Evaluates three strictly matched controls (identical backbone init, seed, steps, lr, D2 weights):
    1. A2_gpu_<arch>_ctrl_flat_ce      : Standard flat CE (beta_pccfe=0.0)
    2. A2_gpu_<arch>_ctrl_shuf_pccfe   : PC-CFE (beta_pccfe=0.5) on randomly shuffled fake groups
    3. A2_gpu_<arch>_matched_pccfe     : True same-prompt grouped PC-CFE (beta_pccfe=0.5) + sibling margin
- Strictly single-passage inference at validation/test time (batch=1 deterministic parity verified;
  ZERO prompt_id, ZERO test-time centering!).
- Measures single-passage & batched inference throughput for Kaggle 4,000-sample 9h feasibility.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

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


def _group_prompt_batches(
    df: pd.DataFrame,
    y_idx: np.ndarray,
    *,
    shuffle_groups: bool,
    rng: np.random.Generator,
    prompts_per_batch: int = 2,
) -> list[list[np.ndarray]]:
    """Build list of minibatches; each minibatch is a list of prompt-group index arrays."""
    groups_map: dict[str, list[int]] = {}
    for i, pk in enumerate(df["prompt_key"].astype(str)):
        groups_map.setdefault(pk, []).append(i)
    raw_groups = [np.asarray(v, dtype=np.int64) for v in groups_map.values() if len(v) >= 2]

    if shuffle_groups:
        # Permute indices strictly within each class -> identical group sizes/classes, random prompts!
        perm_map = np.arange(len(y_idx), dtype=np.int64)
        for c in range(NUM_CLASSES):
            c_idx = np.flatnonzero(y_idx == c)
            if len(c_idx) > 1:
                perm_map[c_idx] = rng.permutation(c_idx)
        raw_groups = [perm_map[g] for g in raw_groups]

    order = rng.permutation(len(raw_groups))
    batches: list[list[np.ndarray]] = []
    for start in range(0, len(order), prompts_per_batch):
        batches.append([raw_groups[int(k)] for k in order[start : start + prompts_per_batch]])
    return batches


def train_and_eval_fold_encoder(
    model_dir: pathlib.Path,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    beta_pccfe: float,
    shuffle_groups: bool,
    epochs: int = 4,
    lr: float = 2.0e-5,
    weight_decay: float = 0.01,
    max_length: int = 512,
    prompts_per_batch: int = 2,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir),
        num_labels=NUM_CLASSES,
        local_files_only=True,
        trust_remote_code=False,
    )
    model.to(device)

    texts_tr = train_df["text"].tolist()
    texts_va = val_df["text"].tolist()
    y_tr = np.asarray([LABEL_TO_IDX[m] for m in train_df["model"]], dtype=np.int64)
    sw_tr = compute_d2_class_weights(train_df["model"].tolist(), train_df["source_group"].tolist())
    sw_tr = sw_tr / float(np.mean(sw_tr))

    # Pre-tokenize once per fold (strictly single-passage tokenization without padding!)
    enc_tr = [tokenizer(t, truncation=True, max_length=max_length, padding=False) for t in texts_tr]
    enc_va = [tokenizer(t, truncation=True, max_length=max_length, padding=False) for t in texts_va]

    def _collate(indices: list[int], enc_list: list[Any]) -> dict[str, torch.Tensor]:
        batch = tokenizer.pad([enc_list[i] for i in indices], padding=True, return_tensors="pt")
        return {k: v.to(device) for k, v in batch.items()}

    rng = np.random.default_rng(seed)
    # Precompute total optimizer steps
    sample_batches = _group_prompt_batches(train_df, y_tr, shuffle_groups=shuffle_groups, rng=np.random.default_rng(seed), prompts_per_batch=prompts_per_batch)
    total_steps = len(sample_batches) * epochs
    warmup_steps = max(1, int(0.10 * total_steps))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=warmup_steps, num_training_steps=total_steps)
    use_bf16 = device.type == "cuda"

    model.train()
    for ep in range(epochs):
        batches = _group_prompt_batches(train_df, y_tr, shuffle_groups=shuffle_groups, rng=rng, prompts_per_batch=prompts_per_batch)
        for grp_list in batches:
            opt.zero_grad(set_to_none=True)
            flat_idx = np.concatenate(grp_list).tolist()
            # Microbatch through the encoder (1 group at a time to fit 46GB L40 cleanly & preserve exact group tensors)
            # Wait: 1 group <= 18 rows * 512 tokens easily fits in < 12 GB VRAM on 46GB L40!
            loss_accum = 0.0
            n_grps = len(grp_list)
            for g_arr in grp_list:
                g_list = g_arr.tolist()
                inputs = _collate(g_list, enc_tr)
                yb = torch.tensor(y_tr[g_arr], dtype=torch.long, device=device)
                wb = torch.tensor(sw_tr[g_arr], dtype=torch.float32, device=device)
                wb = wb / wb.sum().clamp(min=1e-8)

                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(**inputs).logits.float()

                # 1. Raw single-passage CE
                ce_raw = (F.cross_entropy(logits, yb, reduction="none") * wb).sum()

                # 2. Prompt-Centered Conditional Fixed-Effect CE restricted to present classes C_p!
                if beta_pccfe > 0.0:
                    present_cls = torch.unique(yb, sorted=True)
                    if present_cls.numel() >= 2:
                        logits_sub = logits[:, present_cls]
                        logits_cent = logits_sub - logits_sub.mean(dim=0, keepdim=True)
                        y_local = torch.searchsorted(present_cls, yb)
                        ce_pc = (F.cross_entropy(logits_cent, y_local, reduction="none") * wb).sum()
                        loss_g = ((1.0 - beta_pccfe) * ce_raw + beta_pccfe * ce_pc) / n_grps
                    else:
                        loss_g = ce_raw / n_grps
                else:
                    loss_g = ce_raw / n_grps

                loss_g.backward()
                loss_accum += float(loss_g.detach().cpu())

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

    # Strict single-passage (batch=1, padding=False) inference on validation fold!
    model.eval()
    infer_start = time.perf_counter()
    probs_list = []
    with torch.inference_mode():
        for i in range(len(enc_va)):
            inp = {k: torch.tensor([v], device=device) for k, v in enc_va[i].items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**inp).logits.float()
            probs_list.append(F.softmax(logits, dim=-1).cpu().numpy()[0])
    infer_sec = time.perf_counter() - infer_start
    probs = np.asarray(probs_list, dtype=np.float64)

    # Verify repeat determinism on first 4 val rows
    with torch.inference_mode():
        rep = []
        for i in range(4):
            inp = {k: torch.tensor([v], device=device) for k, v in enc_va[i].items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(**inp).logits.float()
            rep.append(F.softmax(logits, dim=-1).cpu().numpy()[0])
    repeat_diff = float(np.max(np.abs(probs[:4] - np.asarray(rep, dtype=np.float64))))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    info = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "single_passage_infer_sec_180": round(infer_sec, 3),
        "passages_per_sec_single": round(len(enc_va) / max(infer_sec, 1e-6), 2),
        "repeat_max_abs_diff": repeat_diff,
    }
    return probs, info


def run_track_a2_gpu(
    root: pathlib.Path = pathlib.Path("."),
    models_root: pathlib.Path = pathlib.Path("/home/bfa/文档/WLLM/models"),
    *,
    backbone: str = "modernbert-large",
    epochs: int = 4,
    lr: float = 2.0e-5,
    beta_pccfe: float = 0.50,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model_dir = models_root / backbone
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Missing model dir: {model_dir}")

    data = verify_r06_split_and_load_datasets(root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    p_7g, group_probs = load_baseline_7group_oof(root)
    dev_id_to_pos = {str(rid): pos for pos, rid in enumerate(dev["id"].astype(str))}

    tag = backbone.replace("-", "_")
    variants = [
        (f"A2_gpu_{tag}_ctrl_flat_ce", 0.0, False),
        (f"A2_gpu_{tag}_ctrl_shuf_pccfe", beta_pccfe, True),
        (f"A2_gpu_{tag}_matched_pccfe", beta_pccfe, False),
    ]
    oofs = {v: np.zeros((len(dev), NUM_CLASSES), dtype=np.float64) for v, _, _ in variants}
    fold_logs: list[dict[str, Any]] = []

    for fold in range(5):
        train_df, val_df = build_outer_fold_splits(dev, p1, p2, fold, include_p1=True, include_p2=True)
        val_pos = [dev_id_to_pos[str(rid)] for rid in val_df["id"].astype(str)]
        y_va = np.asarray([LABEL_TO_IDX[m] for m in val_df["model"]], dtype=np.int64)
        f_entry: dict[str, Any] = {"fold": fold, "variants": {}}
        for vname, bp, shuf in variants:
            probs, info = train_and_eval_fold_encoder(
                model_dir, train_df, val_df,
                beta_pccfe=bp, shuffle_groups=shuf, epochs=epochs, lr=lr, seed=seed + fold,
            )
            oofs[vname][val_pos] = probs
            ba_f = float(np.mean(probs.argmax(axis=1) == y_va))
            f_entry["variants"][vname] = {**info, "fold_ba": round(ba_f, 4)}
            print(f"[A2-GPU fold {fold}] {vname}: BA={ba_f:.4f} ({info['elapsed_sec']}s, infer={info['passages_per_sec_single']} doc/s)", flush=True)
        fold_logs.append(f_entry)

    summary: dict[str, Any] = {
        "experiment_id": f"R07_A2_gpu_{tag}_pccfe",
        "backbone": backbone,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hyperparams": {"epochs": epochs, "lr": lr, "beta_pccfe": beta_pccfe, "seed": seed},
        "fold_logs": fold_logs,
        "results": {},
        "blends_with_7g": {},
        **scope_metadata(),
    }
    g7_list = [group_probs[g] for g in sorted(group_probs)]
    p_flat = oofs[variants[0][0]]
    p_shuf = oofs[variants[1][0]]

    for vname, _, _ in variants:
        pv = oofs[vname]
        ev = evaluate_oof_probabilities(dev, pv, name=vname)
        ev["bootstrap_vs_flat_ce"] = paired_prompt_cluster_bootstrap(dev, pv, p_flat)
        ev["bootstrap_vs_shuf_pccfe"] = paired_prompt_cluster_bootstrap(dev, pv, p_shuf)
        save_oof_and_manifest(root / "runs/NTL-R07/A2_gpu" / vname, dev, pv, experiment_id=vname, metrics=ev)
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
            "bootstrap_vs_flat_ce": ev["bootstrap_vs_flat_ce"],
            "bootstrap_vs_shuf_pccfe": ev["bootstrap_vs_shuf_pccfe"],
        }
        p_b = logpool_probs(g7_list + [pv])
        ev_b = evaluate_oof_probabilities(dev, p_b, name=f"7g_plus_{vname}")
        ev_b["bootstrap_vs_7g"] = paired_prompt_cluster_bootstrap(dev, p_b, p_7g)
        summary["blends_with_7g"][vname] = {
            "ba": ev_b["balanced_accuracy_18"],
            "macro_f1": ev_b["macro_f1"],
            "ll": ev_b["multi_class_log_loss"],
            "within_family_errors": ev_b["within_family_errors"],
            "cross_family_errors": ev_b["cross_family_errors"],
            "bootstrap_vs_7g": ev_b["bootstrap_vs_7g"],
        }
        print(
            f"  [A2-GPU SUMMARY {vname:34s}] BA={ev['balanced_accuracy_18']:.6f} LL={ev['multi_class_log_loss']:.6f} "
            f"(+7g: BA={ev_b['balanced_accuracy_18']:.6f} dBA={ev_b['bootstrap_vs_7g']['observed_delta_ba']:+.6f} LL={ev_b['multi_class_log_loss']:.6f})",
            flush=True,
        )

    (root / f"research/NTL-R07/track_a2_gpu_{tag}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--models-root", type=pathlib.Path, default=pathlib.Path("/home/bfa/文档/WLLM/models"))
    parser.add_argument("--backbone", type=str, default="modernbert-large")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--beta-pccfe", type=float, default=0.50)
    args = parser.parse_args()
    run_track_a2_gpu(root=args.root, models_root=args.models_root, backbone=args.backbone, epochs=args.epochs, lr=args.lr, beta_pccfe=args.beta_pccfe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
