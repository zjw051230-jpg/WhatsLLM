# NTL-R04 — Experiment Protocol & Independent Baseline Design

- **Goal ID**: `NTL-R04` (Pure Official-Data Independent Baselines & First-Round 5-Fold Experiments)
- **Controller Authorization**: `APPROVE_R04_WITH_TARGETED_PREFLIGHT`
- **Protocol File**: `research/NTL-R04/protocol_config.json`
- **Protocol SHA-256**: `1f0dd38238a34f75fbaed582d95e5a3ec3408665971eaecd05e29bfdf4cea63d` (locked prior to any model training)
- **Date**: `2026-12-08` (Asia/Shanghai)

---

## 1. Scope, Data Contract, and Strict Prohibitions

All NTL-R04 experiments were trained and evaluated exclusively on the authenticated **pure official 120-prompt Dev split** frozen in NTL-R03:

| Asset / Contract | Value / Digest |
|---|---|
| Official `train.csv` SHA-256 | `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707` (2,699 rows, 150 prompts) |
| `split_assignments.csv` SHA-256 | `7257ae846d2b820be42028cd8ac0538860f5613e0bc1c65a705a338b4e550503` |
| `split_manifest.json` SHA-256 | `4ac8e52e360e0cb3cfac2588ab8647bd38f101a1035a39420d3e3b2a1a0d3eb2` |
| Canonical Split SHA-256 | `03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35` |
| Authenticated Dev Rows / Prompts | `2,159` rows across `120` prompt clusters, `18` canonical LLM classes |
| Dev 5-Fold Row Counts | `[432, 432, 432, 432, 431]` (prompt-grouped; zero prompt overlap across folds) |
| Prospective Lockbox Status | **SEALED** (`540` rows / `30` prompts untouched; `0` openings; sentinel absent) |
| External Training Data | **0 rows** (`admit = 0` from NTL-R03 M1 audit) |
| Legacy R01 / `pb115` / `prefit` Caches | **0 bytes loaded or referenced** |

Every baseline entry point loads Dev data exclusively through `whatsllm.lockbox.load_dev_only()` wrapped by `whatsllm.baselines.common.load_authenticated_dev_with_folds()`, and any caller-supplied frame is validated by `authenticate_dev_frame()` against exact canonical `id`, `prompt_id`, exact integer `dev_fold`, `model`, and full `text` equality before fitting or saving.

---

## 2. Pre-Registered Model Families (4 Distinct Tracks)

### 2.1 M2 — CPU Sparse Discriminative Baselines (`B00`–`B03`, Mandatory)
Implemented in `src/whatsllm/baselines/features.py` and `src/whatsllm/baselines/m2_sparse.py` with raw-text preservation (`lowercase=False`, punctuation/quotes/dashes/whitespace/Unicode intact), strictly fold-local TF-IDF vocabularies/IDFs and `StandardScaler(with_mean=False)` fitted on `train_fold` only, and `LogisticRegression(solver="lbfgs", class_weight="balanced", random_state=20261207)`:

| Experiment ID | Feature Scope | Purpose |
|---|---|---|
| `B00_uniform` | Constant `1/18` probability vector | Sanity floor (`BA = 1/18`, `LogLoss = ln(18)`) |
| `B01_char_tfidf_lr` | Raw character n-grams `(2, 5)`, `max_features=80,000`, `min_df=2`, sublinear TF, `C=2.0` | Pure sub-word/punctuation/orthographic baseline |
| `B02_word_style_lr` | Word+punct n-grams `(1, 2)` (`max_features=40,000`) + raw length (7) + length-normalized stylometry (63: punctuation rates, case/digit/TTR/hapax/contraction rates, opening/closing char classes, 30 function-word rates), `C=1.5` | Lexical + stylometric baseline |
| `B02_ablation_no_raw_length` | Identical to `B02` with the 7 raw length features removed | Quantifies raw-length reliance & length-shift risk |
| `B03_combined_sparse_xrtok_lr` | `B01` char + `B02` word + full stylometry + **12 cross-tokenizer features** from two pinned Apache-2.0 tokenizers (`ModernBERT-base` `tokenizer.json` SHA-256 `9fd55248...` & local `Qwen3-8B-Base` `tokenizer.json` SHA-256 `c0382117...`; tokenizer files only, zero Qwen weights used), `C=1.5`, `max_iter=1000` | Primary sparse discriminative baseline |
| `B03_ablation_no_xrtok` | Identical to `B03` with the 12 cross-tokenizer features removed | Isolates marginal value of cross-tokenizer fertility/BPT signals |

### 2.2 M5b — From-Scratch Source-Conditioned Generative N-Gram LMs (CPU, Mandatory)
Implemented in `src/whatsllm/baselines/m5b_ngram_lm.py` as 18 independent class-conditioned language models with zero external corpora and zero `prompt_id` inputs:

- `M5b_byte_ngram5_interp`: Exact 257-symbol alphabet (`0..255` UTF-8 bytes + `<EOS>`, `<BOS>` context-only), order-5 interpolated add-`alpha=0.05` LM (`interp_weights=[0.05, 0.10, 0.15, 0.25, 0.45]`).
- `M5b_char_ngram4_add_alpha`: Fold-local closed character vocabulary + `<UNK>` + `<EOS>`, order-4 interpolated add-`alpha=0.10` LM (`interp_weights=[0.10, 0.20, 0.30, 0.40]`).
- **Leak-free probability calibration**: Within each outer `train_fold` (96 prompts), a deterministic 4-fold prompt-grouped inner CV computes inner OOF raw length-normalized log-likelihoods and fits a single positive scalar temperature `T` by minimizing NLL. Both raw log-likelihoods (`raw_ll_*`), uncalibrated softmax (`uncalibrated_prob_*`), and fold-internal temperature-calibrated probabilities (`prob_*`) are stored in `oof.parquet`.

### 2.3 M3 — Independent From-Scratch Lightweight Encoder Fine-Tuning (MPS, Mandatory Target)
Implemented in `src/whatsllm/baselines/m3_encoder.py` on Apple M3 Max Metal (`device="mps"`, `float32`):

- **Pinned Base Model**: `answerdotai/ModernBERT-base`, Apache-2.0, commit `8949b909ec900327062f0ebf497f51aef5e6f0c8` (`572.96 MiB` total across 5 files; `model.safetensors` SHA-256 verified before every fold via `runs/NTL-R04/base_models/modernbert-base/download_manifest.json`).
- **Zero Leakage & True Independence**: Fresh random 18-class classification head initialized per outer fold (`seed = 20261207 + fold`); train-fold-only inverse-frequency class weights; fixed schedule (`6` epochs, `max_length=384`, `batch_size=16`, `grad_accum_steps=2` → effective batch `32`, `AdamW lr=3e-5`, `weight_decay=0.01`, cosine decay with `10%` warmup, `max_grad_norm=1.0`).
- **No Outer-Fold Peeking**: Final epoch-6 weights are always used for outer validation prediction (`checkpoint_selection = "fixed_final_epoch_no_outer_peeking"`).
- **Stage Gate**: Real-MPS 1-fold smoke (`max_length=128`, 128-row fold-0 train slice, 2 batches) verified finite loss (`2.935`), genuine weight update (`0.00353`), and exact reload (`0.0` logit diff) before full 5-fold MPS training.

### 2.4 M5a — Open-Weight Causal-LM Perplexity Family (Optional → `DEFERRED`)
- **Disposition**: `DEFERRED` per NTL-R04 protocol. Local `reproduction/data/model-cache/qwen3-8b-base-trunk` is a truncated 24/36-layer trunk without `lm_head` and cannot compute valid token log-likelihoods; no complete 3B–4B causal LM exists in local cache, and downloading new large weights solely for optional M5a is prohibited under R04 rules.

---

## 3. Inference, Artifact Security, and Hardware Environment

- **Non-Executable Authenticated Artifacts (`src/whatsllm/baselines/artifacts.py`)**: All 45 saved fold directories (9 models × 5 folds) use zero-`pickle`, zero-`joblib`, SHA-256-verified formats (`model_state.json`, `model_arrays.npz` with `allow_pickle=False`, `model_state.json.gz`, and `artifact_manifest.json`). `M3` checkpoints load strictly with `torch.load(..., map_location="cpu", weights_only=True)` and bind `--resume` to `protocol_sha256`, `base_model_revision`, `base_model_safetensors_sha256`, `checkpoint.pt` SHA-256, `predictions.npz` SHA-256, and fold ID digests.
- **Cold-Start Single-Row Contract (`src/whatsllm/baselines/infer.py`)**: Accepts strictly `['id', 'text']` (rejects `prompt_id`, `model`, nulls, empty strings, duplicate IDs) and predicts every row independently (`1`-row vs `4`-row invariance = `0.00e+00` across all 9 models).
- **Hardware & Runtime**: Apple M3 Max (macOS), Python `3.13.12`, PyTorch `2.15.0` (`mps_available=True`), `transformers 5.26.0`, `tokenizers 0.23.3`, `scikit-learn 1.9.1`, `scipy 1.18.1`, `numpy 2.5.5`, `pandas 3.1.2`.
