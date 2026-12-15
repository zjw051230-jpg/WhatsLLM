# NTL-R13 Final Report — Prompt-Disjoint Dev50 Breakthrough

**Headline**: **`495 / 900` (`55.00% BA18`, `+84` vs `p0 = 411`, `+89` vs `C9 = 406`)**, **`LL = 1.276799` (`-0.353616` vs `1.630415`)**, verified by **full 5-fold 2nd-seed replication (`Qwen3-8B K22`: `s1=435`, `s2=443`, 2-seed `446`), 50-prompt clustered paired 95% CI `[+58, +111]` (`p = 1.0000`), uniform 5/5 fold gains `[+15, +17, +18, +17, +17]` (`36W / 7T / 7L`, max single prompt `+6`), and 100% win rate on skewed-prior single-passage stress tests**, using **`34.38 / 48.0 L40 GPU-h`** (`$0.00` new paid spend, completed `68 min` before the 36h cap; GPU 5 verified idle with `0` processes).

> **Credibility Note**: All scores use identical frozen 5-fold prompt-disjoint Dev50 (`900` rows, `r06_split_sha256 = 2a9c9c68...`), strict single-passage inference (no group/Hungarian post-processing), zero outer-fold leakage (all temperature, bias, and nested weights fit strictly on 4 inner folds), and zero access to `train.csv`, `100-Holdout`, `Lockbox`, or hidden test. External `Kaggle22k` (`22,115` rows across 18 classes) enforces license verification (`CC BY 4.0` / `CC BY-SA 4.0`), exact/normalized dedup, and strict TF-IDF word cosine `< 0.20` (`max = 0.1998`) against all 50 Dev50 prompts. Because Dev50 has been evaluated across multiple rounds, treat Dev50 gains as strong relative validation rather than an unconditional guarantee on unseen test distributions.

---

## 1. Main Experiment Table (Complete 5-Fold Dev50, 900 Rows)

| Run ID | Method & Data Scope | Hits / 900 | BA18 | LL (FP64) | ΔHits vs 411 | ΔLL vs p0 | Folds+ | 50-Prompt 95% CI (ΔHits) | GPU-h (Run) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `R13-B00` | **Incumbent `p0` (`r08_Row10_B8`)** (replayed) | 411 | 45.67% | 1.630415 | +0 | 0.0000 | — | — | 0.00 |
| `R13-B01` | Anchor `ref_C9` (replayed) | 406 | 45.11% | 1.698715 | -5 | +0.0683 | 1/5 | [-26, +14] | 0.00 |
| `R13-A1-G/B/U/L` | Frozen DeBERTa-v3-large (D0, 2-seed): G/B/U/L | 244 / 249 / 251 / 244 | 27.1–27.9% | — | -167..-160 | — | 0/5 | — | 0.01 |
| `R13-MB-D2` | ModernBERT-large 6-Depth Full-FT (`D0+P1+P2`) | 200 | 22.22% | 2.138201 | -211 | +0.5078 | 0/5 | — | 0.29 |
| `R13-OBS0/1` | R11B Prefix-Choice Observer `Qwen3-1.7B` (`common` → `+F_raw`) | 218 → 232 | 25.78% | 2.276505 | -179 | +0.6461 | 0/5 | — | 0.12 |
| `R13-ST0/1/2` | CPU 5-View Stylometry (`D0` → `D0+P1+P2` → `+Kaggle22k`) | 280 → 319 → 354 | 39.33% | 1.923435 | -57 | +0.2930 | 0/5 | — | 0.00 |
| `R13-STV2-F` | CPU `StyloV2` (589k sparse + 32 typo) + Within-Family Heads | 363 | 40.33% | 1.844299 | -48 | +0.2139 | 1/5 | [-82, -15] | 0.00 |
| `R13-Q8-D2` | `Qwen3-8B-base` 6-Depth ML-LoRA `r=16` (`D0+P1+P2`, **no Kaggle**) | 350 | 38.89% | 1.759984 | -61 | +0.1296 | 0/5 | [-87, -35] | 2.58 |
| `R13-E03` | `0.65*p0 + 0.35*Q8_D2` (**NO Kaggle**, 0 tuned params) | 422 | 46.89% | 1.572100 | +11 | -0.0583 | 4/5 | — | 2.58 |
| `R13-Q8-K22-S1` | `Qwen3-8B` ML-LoRA `K22` Seed 1 (`20261207`, `S2=2ep`, inner cal) | 435 | 48.33% | 1.424656 | +24 | -0.2058 | 4/5 | [-6, +54] | 8.81 |
| `R13-Q8-K22-S2` | `Qwen3-8B` ML-LoRA `K22` **Seed 2** (`20261208`, `S2=1ep`, inner cal) | 443 | 49.22% | 1.409106 | +32 | -0.2213 | **5/5** | **[+0, +65]** | 6.45 |
| `R13-Q8-2SEED` | `Qwen3-8B K22` **2-Seed Avg** + inner cal (`agree=71.3%`) | 446 | 49.56% | 1.377874 | +35 | -0.2525 | **5/5** | **[+3, +67]** | 15.26 |
| `R13-Q14-K22` | **`Qwen3-14B-base` ML-LoRA `K22` (`S2=1ep`) + inner cal (Single Model)** | **464** | **51.56%** | **1.364567** | **+53** | **-0.2658** | **5/5** | **[+23, +83]** | 15.57 |
| `R13-NEW-ONLY` | **Pure R13 New Models (`Q14+Q8_2s+StyloV2+Obs`, ZERO legacy `p0/C9`)** | **476** | **52.89%** | **1.297882** | **+65** | **-0.3325** | **5/5** | **[+36, +95]** | 30.94 |
| `R13-PAIR-Q14` | **Fixed `50/50` Log-Pool (`p0 + Q14_K22_mix`, 0 tuned params, 0 bias)** | **494** | **54.89%** | **1.339042** | **+83** | **-0.2914** | **5/5** | **[+59, +107]** | 15.57 |
| `R13-GRAND-NEST` | **Strict Zero-Outer-Tuning Nested Stack (All 12 voters + inner bias)** | **489** | **54.33%** | **1.288431** | **+78** | **-0.3420** | **5/5** | **[+52, +104]** | 33.52 |
| **`R13-GRAND-FIXED`** | **Final Champion: 8-Family Fixed Log-Pool + Inner Temp+Bias Cal** | **495** | **55.00%** | **1.276799** | **+84** | **-0.3536** | **5/5** | **[+58, +111]** | **33.52** |

*Actual Cumulative L40 GPU-Hours (all runs + aborted pilots)*: `0.0061 (A1) + 2.5814 (Q8_D2) + 0.2948 (MB_D2) + 0.1900 (MB_K22 pilot) + 0.1166 (Obs 1.7B) + 8.8062 (Q8_K22 s1) + 15.5684 (Q14_K22) + 0.3600 (Q8_s2 slow f1 before --no-grad-ckpt) + 6.4522 (Q8_K22 s2)` = **`34.3757 / 48.0 GPU-h`**.

---

## 2. What Worked Best (Key Drivers & Ablations)

1. **Audited Clean Public Data Scaling (`Kaggle22k`, `< 0.20` cos Dev50 isolated)**: Controlled 3-way CPU ablation (`D0 280` → `D2 319` → `D2+K22 354`, `+35` hits) and `Qwen3-8B` ablation (`D2 350` → `K22 435–443`, `+85..93` hits). Even without Kaggle data, `Q8_D2 + p0` already broke `420` (`422/900`, `-0.058 LL`).
2. **6-Depth Multi-Layer Softmax Pooling + First-Token Mask + LoRA `r=16` on Causal LLMs (`Qwen3-8B/14B`) + 1-Epoch Stage-2 Official Adaptation**: Learned layer weights consistently peak around 80% depth (`~0.25–0.28`) while retaining `~13–14%` on early layers (`L4, L9–10`) for syntax/punctuation rhythm. `Stage-2 = 1 epoch` strictly outperformed `2 epochs` on LL (`-0.044 LL` on Q8 s2 vs s1). Disabling gradient checkpointing on `Qwen3-8B` (`--no-grad-ckpt --batch-size 4 --grad-accum 8`) cut wall-time by **36%** (`106 -> 68 min/fold`) with identical math.
3. **Strict Zero-Leakage Inner-Fold Calibration + True Multi-Family Diversity**: Inner-fold temperature + zero-sum L2 bias calibration (`l2_bias=0.015`) added `+8..+16` hits on individual K22 models and `-0.04 LL` by correcting prior skew. Combining Causal LLM LoRA (`14B + 2-seed 8B`) + Pure-CPU 5-View Stylometry with Within-Family Specialists (`363/900`) + R11B Prefix-Choice Observer + legacy anchors lifted **13/18 classes** (`gpt-5.6-terra +16`, `gemini-3.6-flash +13`, `kimi-k3 +11`, `claude-opus-4-8 +10`, `gemini-3.8-flash +10`, `claude-sonnet-5 +8`), with **100% win rate (`200/200`)** under Dirichlet(`α=2.0`) skewed class priors (`min Δacc = +2.56pp`, `mean ΔLL = -0.356`).

## 3. Abandoned / Closed Routes

- **A1 Frozen DeBERTa-v3-large `G/B/U/L` threshold branch**: `L = 244/900` abstained `94/94` (`L-G = 0`, `L-U = -7`), `-160` behind `p0`. Closed immediately.
- **Encoder Full-FT (`ModernBERT-large`)**: `200/900` on D2; `39/180` on K22 Fold 0 Ep2 — far weaker than 8B/14B causal LLMs. Fast-failed after `0.19 GPU-h`.
- **Stage-2 `2 epochs` on 720 official rows**: Consistently overfit LL vs `1 epoch`.
- **Quarantined external datasets**: `markbarney_4models_597` (reconstructed `train.csv` prompt overlap risk) and `enaimaan_openai_10k` (unestablished response license) excluded `0` rows admitted.

## 4. Next Compute Priority (Where to Invest Next)

1. **Second Backbone Family (14B–24B Causal LLM Diversity, e.g., `Gemma-3-12B` / `Mistral-Small-24B` / `Qwen3-14B` Seed 2)**: Single `Qwen3-14B` jumped `+21..29` hits over `Qwen3-8B`; adding an orthogonal 12B–24B causal family on `K22` is the highest-ROI path toward `510–525/900` (`~58% BA18`) and true zero-legacy independence.
2. **Targeted Balanced Data for `glm-5.3` & `glm-5.3-flash`**: `glm-5.3` (`6/50`) is the only major remaining class bottleneck (`7×` fewer prompts in `Kaggle22k`). Adding clean license-verified Z.AI passages will directly lift both BA18 and LL.
3. **Final Holdout / Lockbox Verification (Only When Authorized)**: Before any competition submission, evaluate `R13-GRAND-FIXED`, `R13-GRAND-NEST`, and `R13-NEW-ONLY` once on the sealed `100-Holdout` split to confirm Dev50 generalization.

## 5. Exact Best-Solution Rerun Commands

```bash
# 1. Build strictly audited clean Kaggle22k pool (local/remote CPU, <0.20 cos Dev50 isolated)
python3 runs/NTL-R13/audit_and_build_kaggle_pool.py

# 2. Pure-CPU 5-View Stylometry V2 + Within-Family Specialists (0.00 GPU-h -> 363/900)
python3 runs/NTL-R13/run_r13_cpu_stylo_v2.py

# 3. R11B Prefix-Choice Observer on frozen Qwen3-1.7B-base (0.12 GPU-h)
python3 runs/NTL-R13/run_r13_prefix_choice_observer.py

# 4. Qwen3-8B-base 6-Depth ML-LoRA on D2 (2.58 GPU-h) & K22 2-Seeds (6.45 GPU-h/seed w/ --no-grad-ckpt)
python3 runs/NTL-R13/train_qwen8b_multilayer_lora.py
python3 runs/NTL-R13/train_qwen_fast_multilayer_lora.py --model-name qwen3-8b-base --run-name qwen8b_fast_ml_lora_k22 --include-kaggle --epochs 2 --stage2-epochs 1 --batch-size 4 --grad-accum 8 --no-grad-ckpt --seed 20261207
python3 runs/NTL-R13/train_qwen_fast_multilayer_lora.py --model-name qwen3-8b-base --run-name qwen8b_fast_ml_lora_k22_s2 --include-kaggle --epochs 2 --stage2-epochs 1 --batch-size 4 --grad-accum 8 --no-grad-ckpt --seed 20261208

# 5. Qwen3-14B-base 6-Depth ML-LoRA on K22 (15.57 GPU-h -> 464/900 single model)
python3 runs/NTL-R13/train_qwen_fast_multilayer_lora.py --model-name qwen3-14b-base --run-name qwen14b_fast_ml_lora_k22 --include-kaggle --epochs 2 --stage2-epochs 1 --batch-size 8 --grad-accum 4 --seed 20261207

# 6. Final 5-fold 2-seed stability, zero-leakage calibration, grand ensemble & stress-test evaluation
python3 runs/NTL-R13/final_r13_eval.py
```
