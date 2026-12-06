"""Local N09 inference on Apple Metal, derived from the unchanged Kaggle notebook.

This keeps the notebook's feature extraction, LoRA merge, SVC, twin centering,
blend and balancing logic. Device selection and Kaggle input paths are adapted.
"""

from __future__ import annotations

import gc
import glob
import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
DATA_DIR = Path(__file__).resolve().parents[4] / "data"
INPUT_DIR = str(DATA_DIR)
OUTPUT_DIR = HERE / "external-eval-clean-new" / "probability-audit" / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
T0 = time.time()
PARSER = argparse.ArgumentParser()
PARSER.add_argument("--only-model", choices=["lora8b_v1", "lora14b_v1"],
                    help="Run one LoRA branch for a device smoke check; do not call it full N09 inference.")
PARSER.add_argument("--test-csv", type=Path,
                    help="Optional external ID/text-only query file; labels must be kept outside this runner.")
ARGS = PARSER.parse_args()

W_SVC = 1.021
LORAS = {
    "lora8b_v1": dict(w=0.226, twin_w=0.079, bs=16,
                       base=dict(model_type="qwen3", hidden_size=4096, num_hidden_layers=36)),
    "lora14b_v1": dict(w=0.429, twin_w=0.150, bs=8,
                        base=dict(model_type="qwen3", hidden_size=5120, num_hidden_layers=40)),
}
TWIN = dict(thresh=0.85, min_size=2, max_size=18)
LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "claude-fable-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
K = len(LABELS)


def find(pattern: str) -> str:
    hits = sorted(glob.glob(f"{INPUT_DIR}/**/{pattern}", recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


train = pd.read_csv(find("train.csv"))
test = pd.read_csv(ARGS.test_csv) if ARGS.test_csv else pd.read_csv(find("test.csv"))
test["text"] = test["text"].fillna("").astype(str)
y = train["model"].map({label: i for i, label in enumerate(LABELS)}).values
if pd.isna(y).any():
    raise ValueError("official train.csv has labels absent from N09 LABELS")
LOGIT = np.zeros((len(test), K))
print(f"device={DEVICE}; train={train.shape}; test={test.shape}", flush=True)

# N09 notebook cell 3: style-aware four-view character/word SVC on train + pool.
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

FUNCTION_WORDS = set("a an the and or but if while although because as so than that which who whom whose this these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with without for of by over under between through into about is are was were be been being have has had do does did can could will would shall should may might must not no nor all any some each every both either neither other another such only also just very too more most less least here there when where why how what whether then now still yet even much many few little".split())
VIEWS = [("char", 3, 5, 250000, 1.0), ("word", 1, 3, 180000, 0.7),
         ("shape", 2, 6, 60000, 0.5), ("function", 1, 3, 50000, 0.5)]


def shape_text(t: str) -> str:
    return re.sub(r"[^\W\d_]+", lambda m: "X" if m[0].isupper() else "x", t)


def function_text(t: str) -> str:
    return " ".join(w.lower() if w.lower() in FUNCTION_WORDS or not w.isalnum() else "CONTENT"
                    for w in re.findall(r"\w+|[^\w\s]", t))


pool = pd.read_parquet(find("pool_v1.parquet"))
fit_texts = train.text.astype(str).tolist() + pool.text.tolist()
fit_y = np.r_[y, pool.model.map({label: i for i, label in enumerate(LABELS)}).values]
A, B = [], []
for view, lo, hi, max_features, weight in VIEWS:
    prep = shape_text if view == "shape" else function_text if view == "function" else (lambda s: s)
    analyzer = "char" if view == "shape" else "word" if view == "function" else view
    opts = dict(analyzer=analyzer, ngram_range=(lo, hi), lowercase=False, sublinear_tf=True,
                min_df=2, max_features=max_features, dtype=np.float32)
    if analyzer == "word":
        opts["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
    vec = TfidfVectorizer(**opts)
    A.append(vec.fit_transform([prep(t) for t in fit_texts]) * weight)
    B.append(vec.transform([prep(t) for t in test.text]) * weight)
svc = LinearSVC(C=0.5, random_state=42, max_iter=5000, class_weight="balanced").fit(
    hstack(A, format="csr"), fit_y)
P_svc = softmax(svc.decision_function(hstack(B, format="csr")))
LOGIT += W_SVC * np.log(np.clip(P_svc, 1e-9, 1))
del A, B, svc, pool
gc.collect()
print(f"n-gram SVC done ({time.time() - T0:.0f}s)", flush=True)

# N09 notebook cell 5: retain its base truncation, direct LoRA merge and pooled heads.
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModel, AutoTokenizer


def find_base(spec: dict) -> str:
    for cfg_path in sorted(glob.glob(f"{INPUT_DIR}/**/config.json", recursive=True)):
        try:
            cfg = json.load(open(cfg_path))
        except Exception:
            continue
        if all(cfg.get(k) == v for k, v in spec.items()):
            return os.path.dirname(cfg_path)
    raise FileNotFoundError(f"missing Qwen base model {spec}")


def load_trunk(base_dir: str, keep: int, dtype: torch.dtype) -> nn.Module:
    cfg = AutoConfig.from_pretrained(base_dir)
    cfg.num_hidden_layers, cfg.use_cache = keep, False
    if getattr(cfg, "layer_types", None) is not None:
        cfg.layer_types = cfg.layer_types[:keep]
    model = AutoModel.from_pretrained(base_dir, config=cfg, dtype=dtype).to(DEVICE).eval()
    model.norm = nn.Identity()
    return model


@torch.no_grad()
def merge_lora(model: nn.Module, adapter_dir: str) -> None:
    adapter_cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    scale = adapter_cfg["lora_alpha"] / adapter_cfg["r"]
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    modules = dict(model.named_modules())
    for key, A_mat in sd.items():
        if ".lora_A." in key:
            name = key.split(".lora_A.")[0]
            lin = modules[name[name.index("layers."):]]
            B_mat = sd[key.replace(".lora_A.", ".lora_B.")]
            lin.weight.add_(((B_mat.float().to(lin.weight.device) @ A_mat.float().to(lin.weight.device))
                             * scale).to(lin.weight.dtype))


@torch.no_grad()
def lora_features(ckpt_dir: str, base_dir: str, texts: list[str], bs: int):
    meta = json.load(open(os.path.join(ckpt_dir, "meta.json")))
    assert meta["labels"] == LABELS, "label order differs from the checkpoint's heads"
    cfg = meta["cfg"]
    dtype = torch.float16  # N09 uses fp16 on T4; use the same inference dtype on Metal.
    tok = AutoTokenizer.from_pretrained(base_dir)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = load_trunk(base_dir, cfg["keep"], dtype)
    merge_lora(model, os.path.join(ckpt_dir, "adapter"))
    heads = load_file(os.path.join(ckpt_dir, "heads.safetensors"))
    layers, hidden = cfg["layers"], model.config.hidden_size
    norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in layers]).to(DEVICE).float()
    norms.load_state_dict({k[len("norms."):]: v for k, v in heads.items() if k.startswith("norms.")})
    ids = tok(list(texts), add_special_tokens=False, truncation=True, max_length=cfg["max_len"])["input_ids"]
    ids = [row + [tok.eos_token_id] for row in ids]
    order = np.argsort([len(row) for row in ids], kind="stable")
    Z = np.zeros((len(ids), hidden * len(layers)), np.float32)
    for start in range(0, len(order), bs):
        idx = order[start:start + bs]
        enc = tok.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt").to(DEVICE)
        hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
        if not all(torch.isfinite(hs[layer]).all() for layer in layers):
            model.to(torch.bfloat16)
            hs = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
            model.to(dtype)
        mask = enc["attention_mask"].unsqueeze(-1).float().to(DEVICE)
        mask[:, 0] = 0
        den = mask.sum(1).clamp(min=1)
        Z[idx] = torch.cat([nm((hs[layer].to(DEVICE).float() * mask).sum(1) / den)
                            for layer, nm in zip(layers, norms)], -1).cpu().numpy()
        del hs, enc, mask
    del model
    if DEVICE == "mps":
        torch.mps.empty_cache()
    gc.collect()
    return Z, {k: v.float().numpy() for k, v in heads.items() if not k.startswith("norms.")}


# N09 notebook cell 7: topic clusters, plain heads and centered-twin heads.
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

Xt = TfidfVectorizer(stop_words="english", sublinear_tf=True).fit_transform(test.text.tolist())
D = np.clip(1 - (Xt @ Xt.T).toarray(), 0, None)
np.fill_diagonal(D, 0)
groups = fcluster(linkage(squareform(D, checks=False), method="average"), TWIN["thresh"],
                  criterion="distance") if len(test) >= 2 else np.ones(len(test), dtype=int)
size = np.bincount(groups)[groups]
twin_rows = (size >= TWIN["min_size"]) & (size <= TWIN["max_size"])
del D
print(f"topic clusters: {int((size == 1).sum())} singleton rows, {int(twin_rows.sum())} twin rows", flush=True)

selected_loras = {ARGS.only_model: LORAS[ARGS.only_model]} if ARGS.only_model else LORAS
for ckpt_name, mc in selected_loras.items():
    ckpt = os.path.dirname(find(f"{ckpt_name}/meta.json"))
    Z, heads = lora_features(ckpt, find_base(mc["base"]), test.text.tolist(), mc["bs"])
    LOGIT += mc["w"] * np.log(np.clip(softmax(Z @ heads["plain.weight"].T + heads["plain.bias"]), 1e-9, 1))
    if twin_rows.any():
        Zc = Z.copy()
        for group in np.unique(groups[twin_rows]):
            Zc[groups == group] -= Zc[groups == group].mean(0)
        centered = Zc[twin_rows] @ heads["centered.weight"].T + heads["centered.bias"]
        LOGIT[twin_rows] += mc["twin_w"] * np.log(np.clip(softmax(centered), 1e-9, 1))
    del Z
    gc.collect()
    print(f"{ckpt_name} done ({time.time() - T0:.0f}s)", flush=True)

# N09 notebook cell 9: log-probability blend, class balance, submission schema.
P = softmax(LOGIT)
P_raw = P.copy()
if len(test) >= 50:
    target = np.full(K, len(P) / K)
    for _ in range(100):
        P *= target / P.sum(0)
        P /= P.sum(1, keepdims=True)
np.savez_compressed(OUTPUT_DIR / "probabilities.npz", ids=test["id"].astype(str).to_numpy(),
                    labels=np.asarray(LABELS), raw_probs=P_raw, balanced_probs=P)
sub = pd.DataFrame({"id": test["id"].astype(str), "model": np.array(LABELS)[P.argmax(1)]})
out = OUTPUT_DIR / (f"{ARGS.only_model}-smoke.parquet" if ARGS.only_model else "submission.parquet")
sub.to_parquet(out, index=False)
assert list(sub.columns) == ["id", "model"]
assert sub["id"].is_unique and sub["model"].notna().all()
assert sub["model"].isin(LABELS).all()
print(sub["model"].value_counts().to_string(), flush=True)
print(f"wrote {out}; rows={len(sub)}; done in {time.time() - T0:.0f}s", flush=True)
