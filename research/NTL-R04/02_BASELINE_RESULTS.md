# NTL-R04 — Pure-Official 5-Fold Dev Baseline Results

All metrics below are computed exclusively on the identical **2,159-row, 120-prompt authenticated Dev OOF** (`[432, 432, 432, 432, 431]` rows/fold), verified by `whatsllm.metrics.validate_oof_contract()` and independently replayed by GPT-6.2 Sol (`ntl-r04-sol-review-v1` / `v2`).

---

## 1. Main 5-Fold Dev Comparison Table

| Model | Family | Pooled OOF BA | Fold BA Mean ± Std | Fold `[0, 1, 2, 3, 4]` BA | Macro-F1 | Multi-Class LogLoss | Total Wall Time | Peak RSS / MPS |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `B00_uniform` | Floor | `0.0556` | `0.0556 ± 0.0000` | `[0.0556, 0.0556, 0.0556, 0.0556, 0.0556]` | `0.0058` | `2.8904` | `0.0s` | `205 MiB` (CPU) |
| `M5b_byte_ngram5_interp` | Generative Byte LM | `0.2394` | `0.2394 ± 0.0206` | `[0.2106, 0.2407, 0.2292, 0.2523, 0.2640]` | `0.2200` | `2.2768` | `427.5s` | `823 MiB` (CPU) |
| `M5b_char_ngram4_add_alpha` | Generative Char LM | `0.2468` | `0.2468 ± 0.0130` | `[0.2292, 0.2477, 0.2523, 0.2407, 0.2640]` | `0.2347` | `2.2491` | `349.2s` | `393 MiB` (CPU) |
| `B02_ablation_no_raw_length` | Sparse Ablation | `0.2931` | `0.2932 ± 0.0154` | `[0.3009, 0.2755, 0.2870, 0.2870, 0.3154]` | `0.2866` | `2.2012` | `223.7s` | `1,170 MiB` (CPU) |
| **`M3_modernbert_base`** | **Dense Encoder (MPS)** | **`0.2982`** | `0.2982 ± 0.0183` | `[0.3194, 0.2986, 0.2824, 0.2778, 0.3130]` | `0.2915` | **`2.0836`** | `3,378.0s` | `1,438 MiB` / `16.17 GiB` MPS |
| `B01_char_tfidf_lr` | Sparse Char TF-IDF | `0.3038` | `0.3038 ± 0.0184` | `[0.2894, 0.2870, 0.3125, 0.2986, 0.3314]` | `0.2947` | `2.5153` | `20.9s` | `911 MiB` (CPU) |
| `B02_word_style_lr` | Sparse Word+Style | `0.3084` | `0.3084 ± 0.0130` | `[0.3148, 0.3056, 0.2870, 0.3148, 0.3199]` | `0.3008` | `2.2672` | `222.9s` | `206 MiB` (CPU) |
| `B03_ablation_no_xrtok` | Sparse Ablation | `0.3163` | `0.3163 ± 0.0086` | `[0.3102, 0.3079, 0.3125, 0.3241, 0.3269]` | `0.3085` | `2.2768` | `897.9s` | `206 MiB` (CPU) |
| **`B03_combined_sparse_xrtok_lr`** | **Sparse Combined + XR-Tok** | **`0.3232`** | `0.3232 ± 0.0166` | `[0.3310, 0.3333, 0.3032, 0.3079, 0.3406]` | **`0.3160`** | `2.2670` | `896.4s` | `205 MiB` (CPU) |
| **`EXPLORATORY_EQUAL_WEIGHT_NOT_M6`** | **`1/3 B03 + 1/3 M5b_byte + 1/3 M3`** | **`0.3639`** | — | — | **`0.3511`** | **`1.8465`** | — | Frozen OOF only (0 tuned params) |

> **Labeling Note**: `EXPLORATORY_EQUAL_WEIGHT_NOT_M6` uses fixed untuned `1/3` weights solely to test cross-family complementarity on frozen OOFs. Formal stacking, calibration, and post-processing (`M6`) belong to R05+.

---

## 2. Paired Prompt-Cluster Bootstrap Significance (`2,000` Resamples, `120` Clusters)

All 8 pre-registered paired comparisons achieved `100%` scoreable draws (`2,000 / 2,000`, `seed = 20261207`, `delta = BA(B) - BA(A)`):

| Comparison (`A` vs `B`) | Mean BA(`A`) | Mean BA(`B`) | Mean `B − A` | 95% CI (`B − A`) | Interpretation |
|---|---:|---:|---:|---:|---|
| **`EqualBlend` vs `B03`** | `0.3641` | `0.3233` | **`−0.0408`** (`EqualBlend +4.08pp`) | `[-0.0565, -0.0250]` | **Strongly significant** (`EqualBlend >> B03`) |
| `B03` vs `B02` | `0.3233` | `0.3084` | `−0.0149` (`B03 +1.49pp`) | `[-0.0264, -0.0042]` | **Statistically significant** (`B03 > B02`) |
| `B02` vs `B02_no_raw_length` | `0.3084` | `0.2933` | `−0.0151` (`B02 +1.51pp`) | `[-0.0259, -0.0037]` | **Statistically significant** (`raw_length` helps BA on Dev, hurts LogLoss) |
| `M3` vs `B03` | `0.2983` | `0.3233` | `+0.0251` (`B03 +2.51pp`) | `[+0.0042, +0.0463]` | `B03` leads single-model BA; `M3` leads LogLoss by `−0.183` |
| `M5b_byte` vs `B00` | `0.2392` | `0.0556` | `−0.1836` (`M5b_byte +18.36pp`) | `[-0.2019, -0.1653]` | **Strongly above chance** (pure from-scratch byte LM) |
| `B03` vs `B01` | `0.3233` | `0.3039` | `−0.0195` (`B03 +1.95pp`) | `[-0.0394, +0.0019]` | Directional gain (`+1.95pp`; CI barely crosses 0) |
| `B03` vs `B03_no_xrtok` | `0.3233` | `0.3161` | `−0.0072` (`B03 +0.72pp`) | `[-0.0190, +0.0046]` | Directional gain (`+0.72pp`; strongest on short texts) |
| `M5b_byte` vs `M5b_char` | `0.2392` | `0.2468` | `+0.0076` (`M5b_char +0.76pp`) | `[-0.0033, +0.0190]` | Directional advantage for `M5b_char` (`+0.76pp` BA, `−0.028` LogLoss) |

---

## 3. Repeatability, Cold-Start Parity, and Training Diagnostics

1. **CPU Exact Repeatability**:
   - `B03_combined_sparse_xrtok_lr` (`runs/NTL-R04/B03_combined_sparse_xrtok_lr/repeatability.json`): 2 fresh 5-fold runs produced **bit-identical** OOF probability matrices (`exact_oof_probability_match: true`, `exact_metrics_match: true`).
   - `M5b_byte_ngram5_interp` (`runs/NTL-R04/M5b_byte_ngram5_interp/repeatability.json`): 2 fresh 5-fold runs produced **bit-identical** OOF probabilities and exact inner temperatures (`[0.04580, 0.04790, 0.04365, 0.04162, 0.04931]`).
2. **M3 ModernBERT-base MPS Training Health & Repeatability**:
   - Real-MPS smoke (`device="mps"`, `2.01s`, `4.19 GiB` MPS): `train_loss=2.9352`, `weight_delta_norm=0.00353`, `reload_max_abs_logit_diff=0.0`.
   - Full 5-fold MPS training: every fold converged smoothly across 6 fixed epochs (`epoch 1 → 6` mean train loss: fold 0 `2.863→1.082`, fold 1 `2.879→0.896`, fold 2 `2.901→0.856`, fold 3 `2.839→0.858`, fold 4 `2.833→0.983`); per-fold wall time `[722.7s, 662.0s, 665.0s, 664.1s, 664.2s]` (`~11.1–12.0 min/fold`), peak MPS driver allocation `11.1–16.2 GiB`.
   - `dryrun_repeat` (`runs/NTL-R04/M3_modernbert_base/dryrun_repeat_report.json`): 32 held-out rows reloaded twice → `max_abs_diff = 0.0` (`< 1e-5`).
3. **Cold-Start Non-Executable Inference Parity (All 45 Folds)**:
   - Independently verified by GPT-6.2 Sol (`ntl-r04-sol-review-v2`): **135/135** held-out label matches across all 9 models × 5 folds (`0.00e+00` max probability diff for all 8 CPU models; `4.23e-6` max CPU-vs-MPS float32 diff for `M3`).
4. **Transparent Operational Notes**:
   - **B03 L-BFGS wall time (`~180s/fold`)**: Stacking L2-normalized sparse TF-IDF blocks with `StandardScaler` dense stylometric/cross-tokenizer blocks creates scale heterogeneity that causes L-BFGS to reach `max_iter=1000`. Already-completed pre-registered B01–B03 models were left untouched for protocol integrity; block-wise feature scaling or SAGA/Saga-L2 tuning is deferred to R05.
   - **macOS `ru_maxrss` telemetry correction**: On macOS, `resource.getrusage().ru_maxrss` returns bytes rather than KiB; an early helper multiplied `< 10^9` values by `1024`. The helper was fixed using `sys.platform == "darwin"`, and affected `*_metrics.json` / `M3/fold_0/fold_report.json` RSS fields were corrected by exact division by `1,024` with explicit `"peak_rss_bytes_unit_fix"` provenance (zero OOF predictions or metrics were altered; verified by Sol v2).
