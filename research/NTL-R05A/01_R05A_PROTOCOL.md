# NTL-R05A — Experiment Protocol, Preflight Evidence & Change Ledger

- **Goal ID**: `NTL-R05A` (Independent Model Fingerprinting Algorithm Pilot: Class-Bias Calibration & Prompt-Disentangled Supervised Contrastive Learning)
- **Controller Decision**: `ACCEPT_R04_REPORTED_EVIDENCE / APPROVE_R05A_WITH_PREFLIGHT`
- **Protocol File**: `research/NTL-R05A/protocol_config.json`
- **Protocol SHA-256**: `4215ef2fcdaffdf8c695fb71515967d1f3ede9568065c7d8b61a044dd39a4f7c` (locked before any training)
- **Date**: `2026-12-08` (Asia/Shanghai)

---

## 1. Preflight Verification Evidence (All Green Before Training)

| Asset / Check | Verified Digest / Measurement | Status |
|---|---|---|
| `research/NTL-R04/NTL-R04_reports_2026-12-08.zip` | `88,277` bytes, `23` files, SHA-256 `583209de46044fd816679c0a0777f438197084433c18abde9dc67b12691741d4` | `PASS` |
| `research/NTL-R04/protocol_config.json` | Full SHA-256 `1f0dd38238a34f75fbaed582d95e5a3ec3408665971eaecd05e29bfdf4cea63d` | `PASS` |
| `reproduction/data/official/train.csv` | SHA-256 `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707` (`2,699` rows, `150` prompts) | `PASS` |
| `research/NTL-R03/artifacts/split_manifest.json` | `canonical_split_sha256` = `03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35` | `PASS` |
| Authenticated Dev Split | `2,159` rows, `120` prompt clusters, 5 folds `[432, 432, 432, 432, 431]`, `18` canonical labels | `PASS` |
| Prospective Lockbox | **SEALED** (`540` rows / `30` prompts untouched, `0` openings, sentinel absent) | `PASS` |
| Existing R03+R04 Unit Test Suite | `51 / 51 PASS` before R05A code authoring | `PASS` |
| Shared `/Users/zhangjiawei/Documents/小插件/anti-codex` | Clean working tree (`git status --porcelain` empty), strictly read-only | `PASS` |
| External Data Admission | `0` external rows admitted (`admit = 0` preserved from NTL-R03) | `PASS` |

> **Epistemic Scope Note**: All hypotheses tested in NTL-R05A originated from R04 Dev exploration; this round's Dev 5-fold evaluation remains development-set evidence (not an independent unseen blind test or Kaggle LB guarantee). Prospective Lockbox remains sealed and is historical-exposure-aware (never treated as a brand-new blind set).

---

## 2. Frozen Experiment Matrix & Hyperparameters

### 2.1 Task A1 — Nested Class-Bias Calibration for Generative N-Gram LMs (CPU, Mandatory)
- **Hypothesis**: Source-conditioned n-gram LMs suffer from per-class baseline cross-entropy/length/prior offsets that create probability sinks (e.g., `gemini-3.7-flash` in R04). A regularized zero-sum class bias vector `b` fitted strictly inside each outer fold may improve standalone BA and ensemble quality.
- **Source Models**: `M5b_byte_ngram5_interp` (primary) and `M5b_char_ngram4_add_alpha` (secondary pre-registered replication), reusing exact R04 n-gram orders, smoothing `alpha`, and interpolation weights without grid search.
- **Strict Nested Cross-Fitting (Zero Second-Layer Leakage)**:
  - For each outer fold `k in {0, 1, 2, 3, 4}`, outer `train_fold` comprises the 4 remaining original Dev folds (`96` prompts).
  - Each of those 4 inner folds (`24` prompts) is held out in turn while a fresh `SourceConditionedNgramLM` is fitted strictly on the other 3 inner folds (`72` prompts) to produce leak-free inner OOF raw log-likelihoods `S_inner` (`~1,727 x 18`). Outer-fold R04 pooled OOFs are **never** reused to fit any calibrator.
  - Both `A1-T` and `A1-TB` minimize the **exact same outer-train-only class-balanced NLL** (`w_i = N / (18 * N_{y_i})`, normalized to mean `1.0`):
    - **`A1-T`**: `p = softmax(s / T)`, `T in [0.005, 50.0]`, `b = 0`.
    - **`A1-TB`**: `p = softmax(s / T + b)`, `T in [0.005, 50.0]`, `sum(b) = 0` (exact 17-d orthonormal Helmert basis), `|b_c| <= 5.0`, single pre-registered L2 penalty `0.5 * 0.05 * ||b||_2^2`.
  - Outer validation fold `k` uses the authenticated R04 96-prompt outer-fold model (`load_ngram_artifact`, SHA-256 verified and checked against R04 `oof.parquet` `raw_ll_*` to `< 1e-10`). Both class-balanced calibration intent and unweighted Multi-Class LogLoss / Brier / 15-bin ECE are reported transparently.

### 2.2 Task A2 — M4 Prompt-Aware Supervised Contrastive Learning (Primary Training Experiment)
- **Hypothesis**: Pulling together same-LLM passages from *different* prompts while contrasting against *same-prompt different-LLM* hard negatives and other-class negatives may disentangle writing style from prompt topic.
- **Shared Base & Paired Controls (All 5 Folds)**:
  - Pinned R04 general open-source encoder: `answerdotai/ModernBERT-base` (Apache-2.0, commit `8949b909ec900327062f0ebf497f51aef5e6f0c8`, `model.safetensors` SHA-256 `340ac08b...`).
  - Fresh 18-class classification head initialized per outer fold with identical seed (`20261207 + fold`) across paired `A2_CE_modernbert` and `A2_SC_modernbert` **before** constructing the training-only 2-layer MLP projection head (`768 → 256 → 128`, discarded at inference).
  - Exact shared schedule: `max_length=384` (dynamic batch padding), `epochs=6`, `108` batches/epoch, `prompts_per_batch=4`, `classes_per_batch=4` → `microbatch_size = contrastive_batch_size = 16`, `grad_accum_steps=2` (`effective_ce_batch_size=32`; no cross-microbatch contrastive negatives claimed), `AdamW(lr=3e-5, weight_decay=0.01)`, cosine decay (`warmup_ratio=0.10`), `max_grad_norm=1.0`, `float32`, train-fold-only inverse-frequency CE class weights, fixed epoch-6 weights (`checkpoint_selection="fixed_final_epoch_no_outer_peeking"`).
  - **Paired Arms**:
    - **`A2_CE_modernbert`**: Class-weighted CE only (`lambda = 0.0`), exact prompt-aware sampler. Isolates the effect of prompt-aware sampling from contrastive loss.
    - **`A2_SC_modernbert`**: Exact same CE + `0.10 * L_supcon` (`tau = 0.10`), where positives are strictly `(y_i == y_j) & (prompt_i != prompt_j)`, self and `(y_i == y_j) & (prompt_i == prompt_j)` are masked out (never treated as negatives), anchors without positives are skipped cleanly, and zero-anchor batches return finite `0.0`.
  - **Pre-Training Technical Smoke (Real Apple M3 Max MPS, Zero Outer Validation)**: Verified bit-identical step-0 CE loss (`2.8195483684539795`), finite SupCon scale (`1.90`, weighted `0.19`), genuine weight updates (`0.483`/`0.481`), and `0.0` reload diff before full 5-fold execution.

### 2.3 Task A3 — Fold-Local Hierarchical Family Classifier (Optional CPU Baseline)
- **`A3_hier_family_b03_lr`**: Identical fold-local B03 feature pipeline (`C=1.5`, `max_iter=1000`, `class_weight="balanced"`), predicting 6 predeclared vendor families (`LABEL_TO_FAMILY`) × within-family conditional classifiers for multi-class families (`anthropic`, `google`, `openai`, `zai`; singleton `moonshot`/`qwen` conditional probability = `1.0`), combined softly via `p(y|x) = p(f(y)|x) * p(y|f(y), x)` with zero hard family gating.

### 2.4 Pre-Registered Fixed Comparison Blends (`EXPLORATORY_FIXED_EQUAL_WEIGHT_NOT_M6`)
All blends use fixed untuned `1/3` probability averages over frozen outer-fold OOFs (no weight tuning, never claimed as formal M6):
- `F0_r04_ref`: `1/3 R04 B03 + 1/3 R04 M5b_byte + 1/3 R04 M3`
- `F1_a1_t`: `1/3 R04 B03 + 1/3 A1_T_byte + 1/3 R04 M3`
- `F2_a1_tb`: `1/3 R04 B03 + 1/3 A1_TB_byte + 1/3 R04 M3`
- `F_CE_a2_ce`: `1/3 R04 B03 + 1/3 R04 M5b_byte + 1/3 A2_CE_modernbert`
- `F3_a2_sc`: `1/3 R04 B03 + 1/3 R04 M5b_byte + 1/3 A2_SC_modernbert`
- `F4_a1tb_a2sc` (pre-registered exploratory candidate): `1/3 R04 B03 + 1/3 A1_TB_byte + 1/3 A2_SC_modernbert`

**Primary Pre-Registered Bootstrap Comparisons (`2,000` prompt-cluster resamples, `seed=20261207`)**:
1. `A1_TB_byte` vs `A1_T_byte`
2. `F2_a1_tb` vs `F0_r04_ref`
3. `A2_SC_modernbert` vs `A2_CE_modernbert`
4. `F3_a2_sc` vs `F_CE_a2_ce`

---

## 3. Execution & Change Ledger (Transparent Provenance)

1. **Sampler Coverage Upgrade (Pre-Training, Zero Outer Evaluation)**: During full-fold-0 sampler verification prior to A2 training, adding unvisited-cell priority raised single-epoch unique row coverage from `68.6%` to `87.7%` (`1,515 / 1,727` rows/epoch, `100%` valid anchors, `3.0` cross-prompt positives, `3.0` same-prompt hard negatives) for BOTH paired arms identically.
2. **User-Authorized Hardware Switch for A2 (Mac MPS → Remote Free NVIDIA L40 GPUs 3/5/6/7)**:
   - After user pause at `05:11` CST (when local Mac MPS had completed only `A2_CE` Fold 0, archived untouched to `runs/NTL-R05A/A2_CE_modernbert_mac_mps_paused_fold0_backup/`), the user explicitly authorized running A2 on the newly verified remote 8×L40 server (`~/文档/WLLM/`, strict zero-deletion rule, only free GPUs `3, 5, 6, 7`, busy GPUs `0, 1, 2, 4` untouched).
   - To preserve strict hardware/numerical parity between `A2_CE` and `A2_SC`, **all 5 folds (`0..4`) of BOTH `A2_CE` and `A2_SC`** were trained from scratch on identical NVIDIA L40 CUDA `float32` using the exact SHA-256-verified `ModernBERT-base` (`340ac08b...`), then synced back to Mac and verified by CPU `dryrun_repeat` (`0.0`) and cold-start single-row inference (`1v4 = 0.00e+00`, `CPU vs CUDA <= 1.77e-5`).
3. **Pandas 3.0 Unicode NPZ Fix (`src/whatsllm/experiments/r05a/a2_supcon.py:396`)**: Explicit `np.asarray(val.id.astype(str).tolist(), dtype=str)` ensured `.npz` ID arrays remain fixed-width Unicode under pandas 3.0 and load strictly with `allow_pickle=False`.
4. **No Modifications to R03/R04 Code or Artifacts**: All protected hashes (`train.csv`, `split_assignments.csv`, `split_manifest.json`, `R02/R03/R04` ZIPs, `R04 protocol_config.json`, shared `anti-codex`) remain byte-identical.

---

## 4. Literature References (Concepts Only; Independent Implementation)

- Khosla et al. (2020), *Supervised Contrastive Learning*, NeurIPS 2020 (`https://papers.neurips.cc/paper_files/paper/2020/hash/d89a66c7c80a29b1bdbab0f2a1a94af8-Abstract.html`).
- Hu et al. (2024), *Contrastive Disentanglement for Authorship Attribution* (`ContrastDistAA`), Companion Proceedings of the ACM on Web Conference 2024 / SocialNLP '24 (`https://doi.org/10.1145/3589335.3652501`) — verified via web search on `2026-12-08`; cited solely as conceptual motivation for content/style disentanglement, not claimed as validated on this competition.
- scikit-learn documentation, *Nested versus non-nested cross-validation* (`https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html`).
