"""Shared verified data loading, single-passage stylometry, metrics, and bootstrap for NTL-R07.

Hard contracts:
- Strictly Dev-50 (900 rows, 5-fold GroupKFold) + admitted P1 (2,466) + P2 (767).
- NEVER touches official train.csv or the 100 Holdout prompts.
- All feature extraction and inference operate strictly on independent single passages
  (no prompt_id, no test-time prompt centering, no batch-dependent statistics).
- Zero pickle serialization: only JSON, CSV, Parquet, and allow_pickle=False .npy/.npz.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import re
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from whatsllm.metrics import evaluate_predictions
from whatsllm.schema import CANONICAL_LABELS

R06_SPLIT_SHA256 = "2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00"
TRAINING_SCOPE = "LOCAL_RESEARCH_ONLY"
SUBMISSION_SCOPE = "NOT_SUBMISSION_CLEARED"
BOOTSTRAP_SEED = 20261207
BOOTSTRAP_DRAWS = 2000

LABELS: tuple[str, ...] = tuple(CANONICAL_LABELS)
LABEL_TO_IDX: dict[str, int] = {lbl: idx for idx, lbl in enumerate(LABELS)}
NUM_CLASSES = len(LABELS)

FAMILY_MAP: dict[str, str] = {}
for _lbl in LABELS:
    if _lbl.startswith("claude-"):
        FAMILY_MAP[_lbl] = "anthropic"
    elif _lbl.startswith("gemini-"):
        FAMILY_MAP[_lbl] = "google"
    elif _lbl.startswith("gpt-"):
        FAMILY_MAP[_lbl] = "openai"
    elif _lbl.startswith("glm-"):
        FAMILY_MAP[_lbl] = "zai"
    elif _lbl.startswith("kimi-"):
        FAMILY_MAP[_lbl] = "moonshot"
    elif _lbl.startswith("qwen"):
        FAMILY_MAP[_lbl] = "alibaba"
    else:
        raise ValueError(f"Unknown label family for {_lbl}")

FAMILY_MEMBERS: dict[str, list[str]] = {}
for _lbl in LABELS:
    FAMILY_MEMBERS.setdefault(FAMILY_MAP[_lbl], []).append(_lbl)

MULTI_CLASS_FAMILIES: tuple[str, ...] = ("anthropic", "google", "openai", "zai")

# Expanded closed-class function & discourse words (deterministic, label-free)
FUNCTION_WORDS: tuple[str, ...] = (
    "the", "of", "and", "to", "a", "in", "that", "is", "it", "for", "as", "with", "on", "be",
    "by", "this", "are", "or", "from", "at", "not", "an", "but", "which", "can", "also", "more",
    "however", "while", "though", "yet", "still", "rather", "often", "even", "just", "only",
    "both", "each", "whether", "because", "since", "although", "thus", "therefore", "furthermore",
    "moreover", "indeed", "perhaps", "simply", "actually", "essentially", "particularly", "especially",
    "into", "through", "over", "under", "between", "among", "within", "without", "across", "beyond",
    "against", "during", "before", "after", "when", "where", "why", "how", "what", "who", "whose",
    "their", "its", "his", "her", "our", "your", "they", "them", "we", "us", "you", "one", "ones",
    "such", "these", "those", "some", "any", "many", "much", "most", "few", "several", "all",
    "has", "have", "had", "was", "were", "been", "being", "will", "would", "could", "should", "may", "might",
    "must", "do", "does", "did", "than", "then", "so", "if", "unless", "until", "once", "instead",
    "meanwhile", "nonetheless", "nevertheless", "ultimately", "finally", "generally", "typically",
    "frequently", "rarely", "merely", "virtually", "nearly", "almost", "quite", "very", "too",
    "well", "now", "here", "there", "always", "never", "sometimes", "usually", "already", "again",
)
FUNCTION_WORD_SET: frozenset[str] = frozenset(FUNCTION_WORDS)

_WORD_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
_SENT_RE = re.compile(r"[.!?]+")
_TOKEN_RE = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*|\d+(?:[.,]\d+)*|[^\w\s]")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def scope_metadata() -> dict[str, str]:
    return {
        "training_scope": TRAINING_SCOPE,
        "competition_submission_scope_status": SUBMISSION_SCOPE,
        "r06_split_sha256": R06_SPLIT_SHA256,
    }


def verify_r06_split_and_load_datasets(root: pathlib.Path = pathlib.Path(".")) -> dict[str, pd.DataFrame]:
    """Load verified Dev-50, P1, and P2 datasets. Never touches train.csv or Holdout."""
    split_path = root / "research/NTL-R06/artifacts/r06_split_assignments.csv"
    actual_sha = sha256_file(split_path)
    if actual_sha != R06_SPLIT_SHA256:
        raise ValueError(f"R06 split SHA mismatch: {actual_sha} != {R06_SPLIT_SHA256}")

    dev = pd.read_parquet(root / "data/curated/NTL-R06/r06_dev50_projection.parquet")
    dev = dev.sort_values("id").reset_index(drop=True)
    if len(dev) != 900 or dev["prompt_id"].nunique() != 50:
        raise ValueError(f"Invalid Dev-50 shape: {dev.shape}, prompts={dev['prompt_id'].nunique()}")
    if set(dev["model"].unique()) != set(LABELS):
        raise ValueError("Dev-50 missing canonical labels")

    p1 = pd.read_parquet(root / "data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet")
    p1 = p1[["id", "prompt_id", "text", "model"]].copy()
    p1["source_group"] = "p1"
    if len(p1) != 2466 or p1["prompt_id"].nunique() != 137:
        raise ValueError(f"Invalid P1 shape: {p1.shape}")

    p2 = pd.read_parquet(root / "data/curated/NTL-R05B-DATA01/passages_clean_new_incomplete_pool.parquet")
    p2 = p2[["id", "prompt_id", "text", "model"]].copy()
    p2["source_group"] = "p2"
    if len(p2) != 767 or p2["prompt_id"].nunique() != 69:
        raise ValueError(f"Invalid P2 shape: {p2.shape}")

    dev["source_group"] = "official"
    # Guarantee zero prompt_id collision across sources by prefixing prompt_key
    dev["prompt_key"] = "dev::" + dev["prompt_id"].astype(str)
    p1["prompt_key"] = "p1::" + p1["prompt_id"].astype(str)
    p2["prompt_key"] = "p2::" + p2["prompt_id"].astype(str)
    return {"dev": dev, "p1": p1, "p2": p2}


def build_outer_fold_splits(
    dev: pd.DataFrame,
    p1: pd.DataFrame,
    p2: pd.DataFrame,
    fold: int,
    *,
    include_p1: bool = True,
    include_p2: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return strictly separated (train_df, val_df) for outer fold k in 0..4."""
    if fold not in (0, 1, 2, 3, 4):
        raise ValueError(f"Invalid outer fold: {fold}")
    val_df = dev[dev["r06_dev_fold"].astype(int) == fold].copy().reset_index(drop=True)
    train_official = dev[dev["r06_dev_fold"].astype(int) != fold].copy()

    # Hard anti-leakage assertion: disjoint prompt_ids and ids
    val_prompts = set(val_df["prompt_id"].astype(str))
    train_prompts = set(train_official["prompt_id"].astype(str))
    assert val_prompts.isdisjoint(train_prompts), "Prompt overlap between train and val!"
    assert len(val_df) == 180 and len(train_official) == 720

    parts = [train_official[["id", "prompt_id", "prompt_key", "text", "model", "source_group"]]]
    if include_p1:
        parts.append(p1[["id", "prompt_id", "prompt_key", "text", "model", "source_group"]])
    if include_p2:
        parts.append(p2[["id", "prompt_id", "prompt_key", "text", "model", "source_group"]])
    train_df = pd.concat(parts, ignore_index=True)
    assert set(val_df["id"].astype(str)).isdisjoint(set(train_df["id"].astype(str))), "Row ID overlap!"
    return train_df, val_df


def compute_d2_class_weights(
    models: Sequence[str],
    source_groups: Sequence[str],
    *,
    official_to_external_ratio: float = 2.0,
) -> np.ndarray:
    """Exact D2 2:1 official:external effective class mass weighting (matches B03_D2)."""
    n = len(models)
    weights = np.zeros(n, dtype=np.float64)
    models_arr = np.asarray(models, dtype=object)
    src_arr = np.asarray(source_groups, dtype=object)
    is_off = src_arr == "official"

    for lbl in LABELS:
        mask_lbl = models_arr == lbl
        off_mask = mask_lbl & is_off
        ext_mask = mask_lbl & (~is_off)
        n_off = int(off_mask.sum())
        n_ext = int(ext_mask.sum())
        if n_off > 0 and n_ext > 0:
            off_mass = official_to_external_ratio / (official_to_external_ratio + 1.0)
            ext_mass = 1.0 / (official_to_external_ratio + 1.0)
            weights[off_mask] = off_mass / n_off
            weights[ext_mask] = ext_mass / n_ext
        elif n_off > 0:
            weights[off_mask] = 1.0 / n_off
        elif n_ext > 0:
            weights[ext_mask] = 1.0 / n_ext
    # Scale so mean weight == 1.0
    if weights.sum() > 0:
        weights *= n / weights.sum()
    return weights


def extract_single_passage_stylometry(text: str) -> dict[str, float]:
    """Deterministic, single-passage stylometric, typographic, syntactic-rhythm & function-word vector."""
    t = str(text)
    n_char = max(len(t), 1)
    words = _WORD_RE.findall(t)
    n_w = max(len(words), 1)
    w_low = [w.lower() for w in words]
    w_lens = [len(w) for w in words] if words else [0]

    sents = [s.strip() for s in _SENT_RE.split(t) if s.strip()]
    n_s = max(len(sents), 1)
    sent_lens = [len(_WORD_RE.findall(s)) for s in sents] if sents else [0]
    sent_lens_arr = np.asarray(sent_lens, dtype=np.float64)

    # Sentence-initial words & first/last sentence ratios
    first_sent_words = float(sent_lens[0]) if sent_lens else 0.0
    last_sent_words = float(sent_lens[-1]) if sent_lens else 0.0
    sent_len_std = float(np.std(sent_lens_arr)) if len(sent_lens_arr) > 1 else 0.0
    sent_len_cv = sent_len_std / (float(np.mean(sent_lens_arr)) + 1e-6)

    # Clause length between punctuation
    clauses = [c.strip() for c in re.split(r"[,;:—–.!?]+", t) if c.strip()]
    clause_lens = [len(_WORD_RE.findall(c)) for c in clauses] if clauses else [0]

    # Word-length histogram (1..10+)
    wl_arr = np.asarray(w_lens, dtype=np.float64)
    wl_short = float(np.mean(wl_arr <= 3))
    wl_med = float(np.mean((wl_arr >= 4) & (wl_arr <= 6)))
    wl_long = float(np.mean(wl_arr >= 7))
    wl_vlong = float(np.mean(wl_arr >= 10))
    wl_std = float(np.std(wl_arr)) if len(wl_arr) > 1 else 0.0

    # Capitalization beyond sentence-initial
    mid_caps = 0
    all_caps = 0
    for s in sents:
        sw = _WORD_RE.findall(s)
        for idx, w in enumerate(sw):
            if len(w) >= 2 and w.isupper():
                all_caps += 1
            elif idx > 0 and w[0].isupper():
                mid_caps += 1

    # Morphology / suffix ratios
    suf_ing = sum(1 for w in w_low if len(w) > 4 and w.endswith("ing")) / n_w * 100.0
    suf_ed = sum(1 for w in w_low if len(w) > 3 and w.endswith("ed")) / n_w * 100.0
    suf_ly = sum(1 for w in w_low if len(w) > 3 and w.endswith("ly")) / n_w * 100.0
    suf_tion = sum(1 for w in w_low if len(w) > 5 and (w.endswith("tion") or w.endswith("sion"))) / n_w * 100.0
    suf_ity = sum(1 for w in w_low if len(w) > 4 and w.endswith("ity")) / n_w * 100.0
    suf_ment = sum(1 for w in w_low if len(w) > 5 and w.endswith("ment")) / n_w * 100.0
    suf_ive = sum(1 for w in w_low if len(w) > 4 and w.endswith("ive")) / n_w * 100.0
    suf_al = sum(1 for w in w_low if len(w) > 4 and w.endswith("al")) / n_w * 100.0

    # Lexical richness
    wc: dict[str, int] = {}
    for w in w_low:
        wc[w] = wc.get(w, 0) + 1
    hapax = sum(1 for v in wc.values() if v == 1) / n_w
    dis_leg = sum(1 for v in wc.values() if v == 2) / n_w
    ttr = len(wc) / n_w
    root_ttr = len(wc) / math.sqrt(n_w)
    fw_count = sum(1 for w in w_low if w in FUNCTION_WORD_SET)
    fw_ratio = fw_count / n_w

    # Typography & punctuation (critical for Kimi/GPT/GLM/Claude separation!)
    n_em_dash = t.count("—")
    n_en_dash = t.count("–")
    n_hyphen = t.count("-")
    n_curly_q = t.count("“") + t.count("”") + t.count("’") + t.count("‘")
    n_straight_q = t.count('"') + t.count("'")
    total_q = n_curly_q + n_straight_q

    # Punctuation transition patterns (e.g. spaced vs unspaced em-dash, comma-and, etc.)
    spaced_em_dash = t.count(" — ")
    unspaced_em_dash = n_em_dash - spaced_em_dash
    comma_and = len(re.findall(r",\s+and\b", t, flags=re.IGNORECASE))
    comma_but = len(re.findall(r",\s+but\b", t, flags=re.IGNORECASE))
    comma_which = len(re.findall(r",\s+which\b", t, flags=re.IGNORECASE))
    comma_while = len(re.findall(r",\s+while\b", t, flags=re.IGNORECASE))
    colon_cap = len(re.findall(r":\s+[A-Z]", t))
    semi_ratio = t.count(";") / n_s
    colon_ratio = t.count(":") / n_s

    feats: dict[str, float] = {
        "log_n_words": math.log1p(len(words)),
        "log_n_chars": math.log1p(len(t)),
        "mean_word_len": float(np.mean(wl_arr)),
        "std_word_len": wl_std,
        "wl_short": wl_short,
        "wl_med": wl_med,
        "wl_long": wl_long,
        "wl_vlong": wl_vlong,
        "ttr": ttr,
        "root_ttr": root_ttr,
        "hapax_ratio": hapax,
        "dis_leg_ratio": dis_leg,
        "fw_ratio": fw_ratio,
        "n_sents": float(len(sents)),
        "words_per_sent": len(words) / n_s,
        "sent_len_std": sent_len_std,
        "sent_len_cv": sent_len_cv,
        "first_sent_ratio": first_sent_words / (len(words) / n_s + 1e-6),
        "last_sent_ratio": last_sent_words / (len(words) / n_s + 1e-6),
        "mean_clause_len": float(np.mean(clause_lens)),
        "clauses_per_sent": len(clauses) / n_s,
        "em_dash_rate": n_em_dash / n_w * 100.0,
        "has_em_dash": float(n_em_dash > 0),
        "spaced_em_dash_frac": spaced_em_dash / (n_em_dash + 1e-6),
        "unspaced_em_dash_rate": unspaced_em_dash / n_w * 100.0,
        "en_dash_rate": n_en_dash / n_w * 100.0,
        "hyphen_rate": n_hyphen / n_w * 100.0,
        "dbl_hyphen_rate": t.count("--") / n_w * 100.0,
        "semicolon_rate": t.count(";") / n_w * 100.0,
        "semicolon_per_sent": semi_ratio,
        "has_semicolon": float(t.count(";") > 0),
        "colon_rate": t.count(":") / n_w * 100.0,
        "colon_per_sent": colon_ratio,
        "has_colon": float(t.count(":") > 0),
        "colon_cap_rate": colon_cap / (t.count(":") + 1e-6),
        "comma_rate": t.count(",") / n_w * 100.0,
        "comma_per_sent": t.count(",") / n_s,
        "paren_rate": t.count("(") / n_w * 100.0,
        "quote_curly_rate": n_curly_q / n_w * 100.0,
        "quote_straight_rate": n_straight_q / n_w * 100.0,
        "has_curly_quote": float(n_curly_q > 0),
        "has_straight_quote": float(n_straight_q > 0),
        "curly_quote_share": n_curly_q / (total_q + 1e-6),
        "excl_rate": t.count("!") / n_w * 100.0,
        "quest_rate": t.count("?") / n_w * 100.0,
        "ellipsis_rate": (t.count("...") + t.count("…")) / n_w * 100.0,
        "digit_rate": sum(c.isdigit() for c in t) / n_char * 100.0,
        "upper_rate": sum(c.isupper() for c in t) / n_char * 100.0,
        "mid_cap_rate": mid_caps / n_w * 100.0,
        "all_cap_rate": all_caps / n_w * 100.0,
        "non_ascii_rate": sum(ord(c) > 127 for c in t) / n_char * 100.0,
        "contraction_rate": sum(("'" in w or "’" in w) for w in words) / n_w * 100.0,
        "comma_and_rate": comma_and / n_s,
        "comma_but_rate": comma_but / n_s,
        "comma_which_rate": comma_which / n_s,
        "comma_while_rate": comma_while / n_s,
        "suf_ing": suf_ing,
        "suf_ed": suf_ed,
        "suf_ly": suf_ly,
        "suf_tion": suf_tion,
        "suf_ity": suf_ity,
        "suf_ment": suf_ment,
        "suf_ive": suf_ive,
        "suf_al": suf_al,
    }
    for fw in FUNCTION_WORDS:
        feats[f"fw_{fw}"] = wc.get(fw, 0) / n_w * 100.0
    return feats


def extract_stylometry_matrix(texts: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    rows = [extract_single_passage_stylometry(t) for t in texts]
    cols = list(rows[0].keys())
    mat = np.asarray([[r[c] for c in cols] for r in rows], dtype=np.float64)
    return mat, cols


def transform_decontented_style_view(text: str, style_vocab: frozenset[str] = FUNCTION_WORD_SET) -> str:
    """Deterministic single-passage content-masked style view.

    Preserves all punctuation, Unicode typography, capitalization pattern, contractions,
    word-length buckets, morphological suffixes, and closed-class function words while
    replacing content words with shape tags to strip topic nouns.
    """
    tokens = _TOKEN_RE.findall(str(text))
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in style_vocab:
            out.append(low)
        elif tok[0].isdigit():
            out.append(f"NUM_{min(len(tok), 4)}")
        elif tok[0].isalpha():
            # Keep deterministic word shape + length bucket + common suffix
            if tok.isupper() and len(tok) >= 2:
                case_tag = "ALLCAP"
            elif tok[0].isupper():
                case_tag = "CAP"
            else:
                case_tag = "low"
            has_apos = "_AP" if ("'" in tok or "’" in tok) else ""
            l_bkt = "S" if len(tok) <= 3 else ("M" if len(tok) <= 6 else ("L" if len(tok) <= 9 else "XL"))
            suf = ""
            for s in ("ing", "tion", "sion", "ment", "ness", "ity", "ive", "ous", "ful", "ed", "ly", "al", "er", "es", "s"):
                if len(low) > len(s) + 2 and low.endswith(s):
                    suf = f"_{s}"
                    break
            out.append(f"CW_{case_tag}_{l_bkt}{has_apos}{suf}")
        else:
            # Preserve exact punctuation & Unicode symbols verbatim!
            out.append(tok)
    return " ".join(out)


def transform_random_mask_control(text: str, *, mask_rate: float, seed: int) -> str:
    """Matched-rate random word-masking control (deterministic per passage+seed, independent of batch)."""
    tokens = _TOKEN_RE.findall(str(text))
    # Deterministic per-passage RNG seeded by text hash + seed so single-passage inference is invariant!
    h = int(hashlib.sha256(f"{seed}::{text}".encode("utf-8")).hexdigest()[:16], 16)
    rng = np.random.default_rng(h)
    out: list[str] = []
    for tok in tokens:
        if tok[0].isalpha():
            if rng.random() < mask_rate:
                out.append("RAND_MASK")
            else:
                out.append(tok.lower())
        else:
            out.append(tok)
    return " ".join(out)


def format_stress_normalize(text: str) -> str:
    """Deterministic surface-format stress normalization (strip curly quotes, em/en dashes -> hyphens)."""
    t = str(text)
    t = t.replace("“", '"').replace("”", '"').replace("’", "'").replace("‘", "'")
    t = t.replace("—", " - ").replace("–", "-").replace("…", "...")
    t = re.sub(r"\s+", " ", t).strip()
    return t


def normalize_probs(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected (N, {NUM_CLASSES}) probs, got {p.shape}")
    if not np.isfinite(p).all():
        raise ValueError("Non-finite probability encountered")
    p = np.clip(p, eps, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def logpool_probs(prob_list: Sequence[np.ndarray], weights: Sequence[float] | None = None, eps: float = 1e-12) -> np.ndarray:
    if not prob_list:
        raise ValueError("Empty prob_list")
    if weights is None:
        w_arr = np.full(len(prob_list), 1.0 / len(prob_list), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = w_arr / w_arr.sum()
    logp = np.zeros_like(prob_list[0], dtype=np.float64)
    for w, p in zip(w_arr, prob_list):
        logp += w * np.log(np.clip(p, eps, 1.0))
    logp -= logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_oof_probabilities(dev: pd.DataFrame, probs: np.ndarray, *, name: str) -> dict[str, Any]:
    """Unified evaluator matching R06/R06A metrics + family/within/cross error breakdown."""
    p = normalize_probs(probs)
    preds = [LABELS[i] for i in p.argmax(axis=1)]
    y_true = dev["model"].tolist()
    y_true_df = dev[["id", "model"]].copy()
    pred_df = pd.DataFrame({"id": dev["id"], "model": preds})
    prob_df = pd.DataFrame({"id": dev["id"]})
    for idx, lbl in enumerate(LABELS):
        prob_df[lbl] = p[:, idx]
    res = evaluate_predictions(y_true_df, pred_df, prob_df)
    exact = sum(a == b for a, b in zip(y_true, preds))
    same_fam = sum(FAMILY_MAP[a] == FAMILY_MAP[b] for a, b in zip(y_true, preds))
    within_err = same_fam - exact
    cross_err = len(y_true) - same_fam

    # Per-family hit & exact counts
    fam_stats: dict[str, dict[str, Any]] = {}
    for fam, members in FAMILY_MEMBERS.items():
        idxs = [i for i, y in enumerate(y_true) if FAMILY_MAP[y] == fam]
        f_hit = sum(1 for i in idxs if FAMILY_MAP[preds[i]] == fam)
        f_exact = sum(1 for i in idxs if preds[i] == y_true[i])
        fam_stats[fam] = {
            "n_rows": len(idxs),
            "family_hit": f_hit,
            "family_hit_rate": f_hit / max(len(idxs), 1),
            "exact_hit": f_exact,
            "exact_rate": f_exact / max(len(idxs), 1),
            "within_family_errors": f_hit - f_exact,
        }

    return {
        "name": name,
        "n_rows": len(dev),
        "balanced_accuracy_18": float(res["balanced_accuracy_18"]),
        "macro_f1": float(res["macro_f1"]),
        "multi_class_log_loss": float(res["multi_class_log_loss"]),
        "exact_hits": int(exact),
        "family_hits": int(same_fam),
        "family_hit_rate": float(same_fam / len(y_true)),
        "within_family_errors": int(within_err),
        "cross_family_errors": int(cross_err),
        "per_class_recall": {k: float(v) for k, v in res["per_class_recall"].items()},
        "family_stats": fam_stats,
        "confusion_matrix_18": res["confusion_matrix_18"],
        **scope_metadata(),
    }


def paired_prompt_cluster_bootstrap(
    dev: pd.DataFrame,
    probs_cand: np.ndarray,
    probs_ref: np.ndarray,
    *,
    n_draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired prompt-cluster bootstrap over all 50 Dev prompts (seed=20261207, 2000 draws).

    Each prompt has exactly 18 rows (one per canonical class), so resampling whole prompts
    with replacement preserves exact class balance in every draw!
    """
    p_c = normalize_probs(probs_cand)
    p_r = normalize_probs(probs_ref)
    y_idx = np.asarray([LABEL_TO_IDX[m] for m in dev["model"]], dtype=np.int64)
    prompt_ids = sorted(dev["prompt_id"].astype(str).unique())
    if len(prompt_ids) != 50:
        raise ValueError(f"Expected 50 Dev prompt clusters, got {len(prompt_ids)}")

    # Precompute per-prompt accuracy (exact BA because each prompt has 1 row per class) and log-loss
    n_p = len(prompt_ids)
    c_acc_p = np.zeros(n_p, dtype=np.float64)
    r_acc_p = np.zeros(n_p, dtype=np.float64)
    c_ll_p = np.zeros(n_p, dtype=np.float64)
    r_ll_p = np.zeros(n_p, dtype=np.float64)

    pid_arr = dev["prompt_id"].astype(str).to_numpy()
    for pi, pid in enumerate(prompt_ids):
        mask = pid_arr == pid
        yi = y_idx[mask]
        assert len(yi) == NUM_CLASSES and len(set(yi.tolist())) == NUM_CLASSES
        c_acc_p[pi] = float(np.mean(p_c[mask].argmax(axis=1) == yi))
        r_acc_p[pi] = float(np.mean(p_r[mask].argmax(axis=1) == yi))
        c_ll_p[pi] = float(-np.mean(np.log(p_c[mask][np.arange(NUM_CLASSES), yi])))
        r_ll_p[pi] = float(-np.mean(np.log(p_r[mask][np.arange(NUM_CLASSES), yi])))

    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_p, size=(n_draws, n_p))
    delta_ba = (c_acc_p[draws] - r_acc_p[draws]).mean(axis=1)
    delta_ll = (c_ll_p[draws] - r_ll_p[draws]).mean(axis=1)

    return {
        "n_clusters": n_p,
        "n_draws": n_draws,
        "seed": seed,
        "observed_delta_ba": float(c_acc_p.mean() - r_acc_p.mean()),
        "delta_ba_ci95_low": float(np.quantile(delta_ba, 0.025)),
        "delta_ba_ci95_high": float(np.quantile(delta_ba, 0.975)),
        "prob_delta_ba_gt_0": float(np.mean(delta_ba > 0.0)),
        "observed_delta_ll": float(c_ll_p.mean() - r_ll_p.mean()),
        "delta_ll_ci95_low": float(np.quantile(delta_ll, 0.025)),
        "delta_ll_ci95_high": float(np.quantile(delta_ll, 0.975)),
        "prob_delta_ll_lt_0": float(np.mean(delta_ll < 0.0)),
    }


def load_baseline_7group_oof(root: pathlib.Path = pathlib.Path(".")) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Replay verified Wave-1 7-group equal logpool (0.412222 BA / 1.761810 LL) from local OOFs."""
    dev = pd.read_parquet(root / "data/curated/NTL-R06/r06_dev50_projection.parquet").sort_values("id").reset_index(drop=True)
    ubs = json.loads((root / "research/NTL-R06A/artifacts/unified_blend_summary.json").read_text())

    def _load(rel_path: str, expected_sha: str) -> np.ndarray:
        fp = root / rel_path
        if sha256_file(fp) != expected_sha:
            raise ValueError(f"Baseline OOF SHA mismatch: {rel_path}")
        df = pd.read_parquet(fp).sort_values("id").reset_index(drop=True)
        assert list(df["id"].astype(str)) == list(dev["id"].astype(str))
        if f"prob_{LABELS[0]}" in df.columns:
            cols = [f"prob_{l}" for l in LABELS]
        elif LABELS[0] in df.columns:
            cols = list(LABELS)
        elif "prob_00" in df.columns:
            cols = [f"prob_{i:02d}" for i in range(NUM_CLASSES)]
        else:
            raise KeyError(f"Unknown prob columns in {rel_path}")
        return normalize_probs(np.column_stack([df[c].to_numpy(dtype=np.float64) for c in cols]))

    group_probs: dict[str, np.ndarray] = {}
    for gname, members in ubs["groups"].items():
        mprobs = [_load(ubs["oof_sources"][m]["relative_path"], ubs["oof_sources"][m]["file_sha256"]) for m in members]
        group_probs[gname] = logpool_probs(mprobs)
    p7 = logpool_probs([group_probs[g] for g in sorted(group_probs)])
    return p7, group_probs


def save_oof_and_manifest(
    out_dir: pathlib.Path,
    dev: pd.DataFrame,
    probs: np.ndarray,
    *,
    experiment_id: str,
    metrics: Mapping[str, Any],
    extra_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write canonical OOF parquet, metrics.json, and SHA-256 artifact_manifest.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    p = normalize_probs(probs)
    df = pd.DataFrame({
        "id": dev["id"].astype(str).to_numpy(),
        "prompt_id": dev["prompt_id"].astype(str).to_numpy(),
        "r06_dev_fold": dev["r06_dev_fold"].astype(int).to_numpy(),
        "model": dev["model"].astype(str).to_numpy(),
        "pred_model": [LABELS[i] for i in p.argmax(axis=1)],
    })
    for idx, lbl in enumerate(LABELS):
        df[f"prob_{lbl}"] = p[:, idx]
    oof_path = out_dir / "oof.parquet"
    df.to_parquet(oof_path, index=False)

    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(dict(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest = {
        "format": "ntl_r07_artifact_manifest_v1",
        "experiment_id": experiment_id,
        **scope_metadata(),
        "extra": dict(extra_meta or {}),
        "files": [
            {"path": "oof.parquet", "size_bytes": oof_path.stat().st_size, "sha256": sha256_file(oof_path)},
            {"path": "metrics.json", "size_bytes": metrics_path.stat().st_size, "sha256": sha256_file(metrics_path)},
        ],
    }
    man_path = out_dir / "artifact_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest
