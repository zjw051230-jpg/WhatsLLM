# NTL-R05A — Algorithm Experiment Results & Diagnostics (A1, A2, A3)

All metrics are computed on the identical **2,159-row, 120-prompt authenticated Dev OOF** (`[432, 432, 432, 432, 431]` rows/fold, `0` external rows, Lockbox SEALED) using `src/whatsllm/experiments/r05a/analysis.py`. All fixed blends use untuned `1/3` probability weights (`EXPLORATORY_FIXED_EQUAL_WEIGHT_NOT_M6`).

---

## 1. Unified 5-Fold Dev Results Table

| Model / Fixed Blend | Track / Hardware | Pooled BA | Fold BA Mean ± Std | Macro-F1 | Multi-Class LogLoss | Brier | 15-Bin ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| `R04_B03` (frozen ref) | M2 Sparse (CPU) | `0.3232` | `0.3232 ± 0.0166` | `0.3160` | `2.2670` | `0.8451` | `0.1627` |
| `R04_M5b_byte` (frozen ref) | M5b Byte LM (CPU) | `0.2394` | `0.2394 ± 0.0206` | `0.2200` | `2.2768` | `0.8604` | `0.0205` |
| `A1_T_byte` | A1 Nested Temp-Only (CPU) | `0.2394` | `0.2394 ± 0.0206` | `0.2200` | `2.2775` | `0.8603` | `0.0189` |
| **`A1_TB_byte`** | **A1 Nested Temp + Bias (CPU)** | **`0.2672`** | `0.2672 ± 0.0186` | **`0.2587`** | **`2.2035`** | **`0.8444`** | `0.0350` |
| `R04_M5b_char` (frozen ref) | M5b Char LM (CPU) | `0.2468` | `0.2468 ± 0.0130` | `0.2347` | `2.2491` | `0.8544` | `0.0198` |
| `A1_T_char` | A1 Nested Temp-Only (CPU) | `0.2468` | `0.2468 ± 0.0130` | `0.2347` | `2.2491` | `0.8544` | `0.0213` |
| **`A1_TB_char`** | **A1 Nested Temp + Bias (CPU)** | **`0.2718`** | `0.2718 ± 0.0192` | **`0.2666`** | **`2.2019`** | **`0.8440`** | `0.0400` |
| `R04_M3` (frozen ref) | M3 ModernBERT Random Batch (MPS) | `0.2982` | `0.2982 ± 0.0183` | `0.2915` | `2.0836` | `0.8361` | `0.1615` |
| **`A2_CE_modernbert`** | **A2 Prompt-Aware CE Control (L40)** | **`0.3093`** | `0.3094 ± 0.0286` | **`0.3032`** | `2.1205` | `0.8489` | `0.1632` |
| **`A2_SC_modernbert`** | **A2 Prompt-Aware CE + 0.10 SupCon (L40)** | `0.3019` | `0.3020 ± 0.0206` | `0.2961` | **`2.0870`** | **`0.8421`** | `0.1721` |
| `A3_hier_family_b03_lr` | A3 Optional Hier. Soft Family (CPU) | `0.3135` | `0.3135 ± 0.0184` | `0.3065` | `2.3986` | `0.8655` | `0.1882` |
| `F0_r04_ref` (`B03 + M5b + M3`) | Fixed 1/3 Blend (NOT M6) | `0.3639` | `0.3639 ± 0.0056` | `0.3511` | `1.8465` | `0.7647` | `0.0539` |
| `F1_a1_t` (`B03 + A1_T + M3`) | Fixed 1/3 Blend (NOT M6) | `0.3639` | `0.3639 ± 0.0051` | `0.3512` | `1.8474` | `0.7648` | `0.0544` |
| `F2_a1_tb` (`B03 + A1_TB + M3`) | Fixed 1/3 Blend (NOT M6) | `0.3663` | `0.3663 ± 0.0087` | `0.3541` | **`1.8343`** | `0.7620` | `0.0507` |
| `F_CE_a2_ce` (`B03 + M5b + A2_CE`) | Fixed 1/3 Blend (NOT M6) | `0.3505` | `0.3505 ± 0.0249` | `0.3406` | `1.8578` | `0.7663` | `0.0464` |
| `F3_a2_sc` (`B03 + M5b + A2_SC`) | Fixed 1/3 Blend (NOT M6) | `0.3635` | `0.3636 ± 0.0136` | `0.3524` | `1.8481` | `0.7643` | `0.0447` |
| **`F4_a1tb_a2sc`** (`B03 + A1_TB + A2_SC`) | Pre-Registered Candidate (NOT M6) | **`0.3686`** | `0.3686 ± 0.0194` | **`0.3579`** | `1.8355` | **`0.7617`** | `0.0471` |

---

## 2. Paired Prompt-Cluster Bootstrap Significance (`2,000` Resamples, `120` Clusters, `100%` Scoreable)

All deltas below are formatted as **`A − B`** (positive `ΔBA` favors `A`; negative `ΔLogLoss` favors `A`):

| Priority | Comparison (`A` vs `B`) | Mean `ΔBA (A − B)` | 95% CI `ΔBA` | Mean `ΔLogLoss (A − B)` | 95% CI `ΔLogLoss` | Verdict |
|---|---|---:|---:|---:|---:|---|
| **Primary** | **`A1_TB_byte` vs `A1_T_byte`** | **`+2.76pp`** | **`[+1.53, +4.03]pp`** | **`−0.0739`** | **`[-0.0811, -0.0664]`** | **SUPPORTED (5/5 folds up)** |
| **Primary** | `F2_a1_tb` vs `F0_r04_ref` | `+0.23pp` | `[-0.42, +0.84]pp` | **`−0.0121`** | **`[-0.0147, -0.0093]`** | Directional BA, significant LogLoss gain |
| **Primary** | `A2_SC_modernbert` vs `A2_CE_modernbert` | `−0.73pp` | `[-2.68, +1.06]pp` | `−0.0332` | `[-0.0720, +0.0068]` | **NEGATIVE standalone BA**; better LogLoss & lower fold std |
| **Primary** | `F3_a2_sc` vs `F_CE_a2_ce` | `+1.30pp` | `[-0.19, +2.73]pp` | `−0.0096` | `[-0.0217, +0.0022]` | **Strong directional blend reversal** (SupCon beats CE in blend) |
| Secondary | `A1_TB_char` vs `A1_T_char` | **`+2.48pp`** | **`[+1.30, +3.57]pp`** | **`−0.0472`** | **`[-0.0537, -0.0405]`** | **REPLICATED (5/5 folds up)** |
| Secondary | `A2_CE_modernbert` vs `R04_M3` | `+1.10pp` | `[-1.02, +3.24]pp` | `+0.0372` | `[-0.0213, +0.0937]` | Prompt-aware sampler helps standalone BA but hurts LogLoss/blend |
| Secondary | `F4_a1tb_a2sc` vs `F0_r04_ref` | `+0.48pp` | `[-1.21, +2.14]pp` | `−0.0108` | `[-0.0271, +0.0057]` | Highest candidate (`0.3686` BA); CI crosses 0 on 120 prompts |
| Secondary | `A3_hier_family_b03_lr` vs `R04_B03` | `−0.99pp` | `[-2.37, +0.42]pp` | **`+0.1314`** | **`[+0.0916, +0.1685]`** | **NEGATIVE** overall; helps `zai` & singletons via 6-family prior |

---

## 3. Deep Findings by Experiment Track

### 3.1 Task A1 — Class-Bias Calibration Eliminates Generative Probability Sinks
- **Mechanism Verified**: Across all 5 strictly nested folds (`T ∈ [0.04037, 0.04392]`, `wall = 76.8–85.3s/fold`), `A1_TB_byte` learned highly consistent negative biases on R04's exact sink classes (`gemini-3.7-flash: −0.4747`, `claude-sonnet-5: −0.3216`, `claude-opus-4-8: −0.2363`, `gpt-5.6-luna: −0.2135`, `gpt-5.6-sol: −0.1853`) and positive biases on starved classes (`claude-fable-5: +0.3085`, `gpt-5.5: +0.2923`, `kimi-k3: +0.2407`, `glm-5.3: +0.2326`, `qwen3.8-max: +0.1679`).
- **Recall Redistribution**: `gemini-3.7-flash` over-prediction fell from `0.733 → 0.575`, lifting `gemini-3.1-pro-preview` (`0.300→0.442`), `claude-opus-4-6` (`0.100→0.225`), `gemini-3.8-flash` (`0.108→0.225`), `gemini-3.6-flash` (`0.200→0.308`), `gpt-5.5` (`0.050→0.150`), and `claude-opus-5` (`0.350→0.442`).
- **Caveat on Probability Semantics & Length Buckets**: Because `A1-TB` minimizes fold-internal class-balanced NLL, its output probabilities reflect equal-class training weighting (not hidden-test class priors); ECE rises slightly (`0.0189 → 0.0350`) while Brier and unweighted Multi-Class LogLoss both improve substantially. Gains concentrate in `71–130` (`+2.95pp`) and `>130` (`+4.87pp`) words, with flat performance on short passages (`≤70` words: `0.2153 → 0.2134`).

### 3.2 Task A2 — Paired CE vs. SupCon: Why Sampling, Calibration, and Embedding Geometry Diverge
- **Hardware & Runtime Parity (NVIDIA L40 CUDA `float32`, 4 Free GPUs `3, 5, 6, 7`)**:
  - `A2_CE_modernbert`: per-fold BA `[0.3380, 0.2731, 0.2940, 0.3032, 0.3387]`, wall `[127.7, 128.2, 126.2, 123.3, 131.1]s` (`636.5s` GPU-sum), peak VRAM `8.27–8.77 GiB`.
  - `A2_SC_modernbert`: per-fold BA `[0.2940, 0.2801, 0.3032, 0.3356, 0.2969]`, wall `[125.8, 131.0, 124.8, 122.4, 130.2]s` (`634.2s` GPU-sum, **0% overhead**), peak VRAM `8.28–8.77 GiB`.
  - **Sampler Stats (Identical Across Both Arms)**: `108` batches/epoch, `microbatch = contrastive_batch_size = 16`, `effective_ce_batch = 32`, `unique_row_coverage = 87.7%–88.7%` (`1,515–1,533 / 1,727` rows/epoch, `mean_repeats ≈ 1.13`), **`100.0%` valid anchors**, `3.0` cross-prompt positives/anchor, `3.0` same-prompt hard negatives/anchor, `~2.1` same-family negatives/anchor, `0` zero-valid batches.
- **Held-Out Validation Embedding Geometry (`A2_SC − A2_CE`, Pair-Weighted Cosine Across 5 Folds)**:
  - `same_model_different_prompt`: `0.5912 → 0.6613` (**`+0.0701`**)
  - `same_prompt_different_model`: `0.4760 → 0.4773` (`+0.0013`) → **topic-disentanglement gap widened by `+0.0688`** (`+0.1152 → +0.1840`).
  - **Critical Negative Diagnostic**: `same_family_different_model` also rose from `0.5753 → 0.6442` (**`+0.0689`**), nearly tying `same_model_different_prompt` (`0.6613`)! Because standard SupCon treats all `y_i != y_j` negatives equally at `microbatch=16` on only `~96` examples/class/fold, it clusters family-level style tightly without separating intra-family siblings — explaining why standalone argmax BA did not beat `A2_CE` (`0.3019` vs `0.3093`).
- **Complementarity Reversal in Fixed Blends**: Despite lower standalone BA than `A2_CE`, `A2_SC` had better probability quality (`LogLoss 2.0870` vs `2.1205`, lower fold variance `0.0206` vs `0.0286`) and stronger orthogonality with `R04_B03` (`68.55%` disagreement, **`0.4686` Oracle Union BA**), driving `F3` (`0.3635`) **`+1.30pp` above `F_CE` (`0.3505`)** and bringing `F4` (`B03 + A1_TB_byte + A2_SC`) to **`0.3686` BA / `1.8355` LogLoss**. (Per protocol, we do NOT claim `F4` as an unbiased selection winner over `F0`, as its 95% CI `[-1.21, +2.14]pp` spans zero on 120 prompts.)

### 3.3 Task A3 — Optional Hierarchical Family Model (`A3_hier_family_b03_lr`)
- **Result (`306–313s/fold` on remote CPU)**: Pooled BA **`0.3135`** (`−0.99pp` vs `R04_B03`'s `0.3232`), LogLoss **`2.3986`** (`+0.1314`, significantly worse).
- **Root Cause & Takeaway**: Balanced 6-family Stage-1 weighting gave singleton families (`qwen`, `moonshot`) `1/6` prior weight instead of `1/18`, inflating `qwen3.8-max` (`0.467→0.608`) and `kimi-k3` (`0.233→0.408`) while harming multi-class families (`anthropic` `0.349→0.288`, `openai` `0.292→0.232`). Notably, within-family `zai` BA jumped **`+6.3pp` (`0.179 → 0.242`)**, confirming that **specialized within-family sibling classifiers have real signal when used as calibrated residual features (not raw uncalibrated multiplicative gating)**.
