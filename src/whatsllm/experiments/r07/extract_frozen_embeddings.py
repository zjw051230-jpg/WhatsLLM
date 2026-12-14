"""Extract label-free, single-passage frozen multi-layer embeddings on a single idle remote L40 GPU.

Zero fine-tuning, zero label access, zero prompt_id access, deterministic single-passage
representations across cached remote backbones (modernbert-large, deberta-v3-large,
qwen3-8b-base, qwen3-14b-base). Saves pure float32 .npy (allow_pickle=False) + SHA-256 manifest.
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
from transformers import AutoModel, AutoTokenizer

from whatsllm.experiments.r07.common import (
    scope_metadata,
    sha256_file,
    verify_r06_split_and_load_datasets,
)


def _pool_layer_hidden(hidden: torch.Tensor, attn_mask: torch.Tensor, *, is_causal: bool) -> torch.Tensor:
    """Pool (B, T, H) -> (B, 3*H): masked mean, masked std, and last-nonpad (or CLS) token."""
    h = hidden.float()
    mask = attn_mask.float().unsqueeze(-1)  # (B, T, 1)
    denom = mask.sum(dim=1).clamp(min=1.0)
    mean = (h * mask).sum(dim=1) / denom
    var = (((h - mean.unsqueeze(1)) ** 2) * mask).sum(dim=1) / denom
    std = torch.sqrt(var.clamp(min=1e-8))
    if is_causal:
        # Last non-padding token
        lengths = attn_mask.long().sum(dim=1) - 1
        lengths = lengths.clamp(min=0)
        end_tok = h[torch.arange(h.size(0), device=h.device), lengths]
    else:
        # CLS / first token
        end_tok = h[:, 0, :]
    return torch.cat([mean, std, end_tok], dim=-1)


@torch.inference_mode()
def extract_backbone_embeddings(
    model_dir: pathlib.Path,
    texts: list[str],
    *,
    is_causal: bool,
    max_length: int = 512,
    batch_size: int = 16,
) -> tuple[np.ndarray, dict[str, Any]]:
    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if is_causal:
        tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=dtype,
        output_hidden_states=True,
        trust_remote_code=False,
    )
    model.eval().to(device)

    n_layers = int(getattr(model.config, "num_hidden_layers", 24))
    # 3 complementary depths: ~50% syntactic, ~75% discourse/stylistic, 100% final
    layer_indices = sorted({max(1, n_layers // 2), max(1, (3 * n_layers) // 4), n_layers})

    def _encode_single(text: str) -> np.ndarray:
        enc = tokenizer(
            text,
            padding=False,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        out = model(**enc, output_hidden_states=True)
        hs = out.hidden_states  # tuple length n_layers+1
        mask = enc["attention_mask"]
        pooled = [_pool_layer_hidden(hs[li], mask, is_causal=is_causal) for li in layer_indices]
        cat = torch.cat(pooled, dim=-1)
        return cat.cpu().numpy().astype(np.float32)

    # Verify exact single-passage determinism on first 4 passages (exact 0.0 diff by construction!)
    c1 = np.vstack([_encode_single(texts[i]) for i in range(4)])
    c2 = np.vstack([_encode_single(texts[i]) for i in range(4)])
    max_abs_diff = float(np.max(np.abs(c1 - c2)))
    rel_diff = float(max_abs_diff / (np.std(c1) + 1e-8))
    print(f"  [{model_dir.name}] layers={layer_indices} dim={c1.shape[1]} single_pass_repeat max_diff={max_abs_diff:.6f} rel={rel_diff:.6f}", flush=True)
    assert max_abs_diff < 1e-3, f"Non-deterministic single-passage embedding: {max_abs_diff}"

    chunks = [_encode_single(t) for t in texts]
    emb = np.vstack(chunks)
    assert emb.shape[0] == len(texts) and np.isfinite(emb).all()

    meta = {
        "model_dir": str(model_dir),
        "model_name": model_dir.name,
        "is_causal": is_causal,
        "n_layers_total": n_layers,
        "layer_indices": layer_indices,
        "max_length": max_length,
        "batch_size": batch_size,
        "dtype": str(dtype),
        "embedding_shape": list(emb.shape),
        "single_vs_batch_max_abs_diff": max_abs_diff,
        "single_vs_batch_rel_diff": rel_diff,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return emb, meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    parser.add_argument("--models-root", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["modernbert-large", "deberta-v3-large", "qwen3-8b-base", "qwen3-14b-base"],
    )
    args = parser.parse_args()

    data = verify_r06_split_and_load_datasets(args.root)
    dev, p1, p2 = data["dev"], data["p1"], data["p2"]
    all_df = pd.concat(
        [
            dev[["id", "prompt_key", "model", "source_group", "text"]],
            p1[["id", "prompt_key", "model", "source_group", "text"]],
            p2[["id", "prompt_key", "model", "source_group", "text"]],
        ],
        ignore_index=True,
    )
    texts = all_df["text"].tolist()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    idx_path = args.out_dir / "row_index.parquet"
    all_df[["id", "prompt_key", "model", "source_group"]].to_parquet(idx_path, index=False)

    manifest_files = [
        {"path": "row_index.parquet", "size_bytes": idx_path.stat().st_size, "sha256": sha256_file(idx_path)}
    ]
    backbone_metas = {}

    for bname in args.backbones:
        mdir = args.models_root / bname
        if not mdir.is_dir():
            print(f"SKIP missing model dir: {mdir}", flush=True)
            continue
        is_causal = bname.startswith("qwen") or bname.startswith("smollm")
        bsz = 8 if "14b" in bname else (12 if "8b" in bname else 32)
        emb, meta = extract_backbone_embeddings(mdir, texts, is_causal=is_causal, max_length=512, batch_size=bsz)
        out_npy = args.out_dir / f"{bname}.npy"
        np.save(out_npy, emb, allow_pickle=False)
        backbone_metas[bname] = meta
        manifest_files.append(
            {"path": out_npy.name, "size_bytes": out_npy.stat().st_size, "sha256": sha256_file(out_npy)}
        )
        print(f"Saved {out_npy} shape={emb.shape} ({meta['elapsed_sec']}s)", flush=True)

    manifest = {
        "format": "ntl_r07_frozen_embeddings_manifest_v1",
        "n_rows": len(all_df),
        "backbones": backbone_metas,
        "files": manifest_files,
        **scope_metadata(),
    }
    (args.out_dir / "embedding_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("DONE frozen embedding extraction!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
