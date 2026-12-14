# NTL-R07 Research Decision Report: Prompt-Invariant & Fine-Grained Authorship Attribution

> **Scope & Compliance**: `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`. All 900 Dev evaluation rows come strictly from the frozen 50-prompt 5-fold GroupKFold split (`r06_split_sha256 = 2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`). Admitted external data is restricted to `P1` (`137` complete 18-class prompts / `2,466` rows) and `P2` (`69` incomplete prompts / `767` rows, zero OpenAI). Official `train.csv` and all 100 Holdout / Lockbox prompts remain **strictly sealed and untouched**. Zero Kaggle submissions, zero new API data, **`$0.00` incremental paid cloud spend** (all `modal_new_01` billable resources deleted & verified at 0 containers / 0 apps / 0 volumes; all R07 experiments executed on the authorized remote 8×L40 server inside `~/文档/WLLM/` on allowlisted idle GPUs `0, 1, 2, 4`).

---

## 1. Executive Summary & Headline Outcomes

Across 65 unified same-evaluator predictors spanning **Tracks A1, A1b, A2 (frozen 4-backbone), A2-GPU (ModernBERT-large end-to-end PC-CFE), B1/B2 (sibling & GLM/Kimi experts), C (decontented style & lexical patch prototypes), and Astra-1 Priorities 1–3 (`R07-NP`, `R07-CT`, `R07-SR`)**, NTL-R07 decisively broke the `logpool_7group_equal` baseline (**`0.412222 BA / 371 hits / 0.398404 Macro-F1 / 1.761810 LL`**) and surpassed the **`0.44` (`396` hits)** strong-candidate bar by **`+10` net hits** — **without any post-hoc ensemble weight search**:

| Rank / Role | Predictor (Fixed Equal Log-Pool) | Hits (/900) | BA | ΔBA vs `7g` [95% CI] | `P(ΔBA>0)` | Macro-F1 | LL ↓ | ΔLL vs `7g` | Within / Cross | Folds > `7g` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **#1 Champion (4-Backbone + C2)** | **`B8 + A2_ctrl_random_neg_supcon`** (9v) | **406** | **0.451111** | **`+3.89 pp` `[+1.44, +6.33] pp`** | **99.85%** | **0.441634** | **1.698715** | **`-0.0631`** | **288 / 206** | **5 / 5** |
| **#2 Single-GPU Encoder Candidate** | **`B8 + ctrl_deberta_shuffled_res_off`** (9v) | **394** | **0.437778** | **`+2.56 pp` `[+0.78, +4.44] pp`** | **99.75%** | **0.424522** | 1.763535 | `+0.0017` | 286 / 220 | 4 / 5 |
| **#3 Overall Log-Loss Champion** | **`7g + A2_ctrl_random_neg_supcon`** (8v) | **392** | **0.435556** | `+2.33 pp` `[-0.11, +4.78] pp` | 96.75% | 0.425781 | **1.665540** | **`-0.0963`** | 298 / 210 | 4 / 5 |
| **#4 Lightweight Soft-NAP Candidate** | **`B8 + ctrl_whole_only_softnap`** (9v) | **390** | **0.433333** | **`+2.11 pp` `[+0.56, +3.67] pp`** | **99.60%** | 0.420946 | 1.784733 | `+0.0229` | **280 / 230** | **5 / 5** |
| **#5 Causal PC-CFE Encoder** | **`B8 + A2_gpu_modernbert_large_matched_pccfe`** (9v) | **388** | **0.431111** | **`+1.89 pp` `[+0.11, +3.67] pp`** | **97.95%** | 0.421414 | 1.742003 | **`-0.0198`** | 285 / 227 | 4 / 5 |
| **Astra-1 Drop-CT Portfolio** | `Portfolio_NP_CT_SR_drop_CT` (`B8+NP+SR`, 10v) | 388 | 0.431111 | `+1.89 pp` `[-0.00, +3.89] pp` | 97.35% | 0.417816 | 1.772068 | `+0.0103` | 292 / 220 | 3 / 5 |
| **Soft-Family Sibling Expert** | `B1_sibling_fused_deconfounded_a035` | 386 | 0.428889 | `+1.67 pp` `[+0.11, +3.22] pp` | 98.10% | 0.418859 | 1.798511 | `+0.0367` | 282 / 232 | 4 / 5 |
| **Ultra-Lightweight CPU Add-on** | `B8 = 7g + C2` (8v, lexical patch MaxSim) | 384 | 0.426667 | `+1.44 pp` `[+0.11, +2.89] pp` | 98.15% | 0.415488 | 1.797506 | `+0.0357` | 289 / 227 | 4 / 5 |
| **Best Standalone Single Model** | `A2_ctrl_flat_ce_frozen` (4-bb frozen linear) | 351 | 0.390000 | (`+5.89 pp` vs `B03_D2` `0.3311`, `p=0.999`) | — | 0.380057 | **1.740286** | **`-0.0215`** | 304 / 245 | 2 / 5 |
| **Frozen Baseline Incumbent** | **`7g`** (`logpool_7group_equal`) | **371** | **0.412222** | — | — | **0.398404** | **1.761810** | — | **302 / 227** | — |
| **Falsified Negative Result** | `B8 + R_CT` (`Portfolio_NP_CT` = `345`, `NP_CT_SR` = `350`) | 343 | 0.381111 | `-3.11 pp` (`-4.56 pp` vs `B8`) | 1.65% | 0.376279 | 1.810885 | `+0.0491` | 310 / 247 | 0 / 5 |

### Simultaneous Breakdown of All Seven Target Error Modes (`7g` → Champion `B8 + A2_ctrl_random_neg_supcon`)

Across the 900 Dev rows (`103` rescued vs `68` spoiled = `+35` net hits, `ΣΔLL = -56.7856`, improving LL in all four `7g` margin quartiles), every one of the seven pre-declared target error modes improved simultaneously with zero net increase in reverse `Claude → GLM` errors:

| Audited Error Pair | `7g` | `B8` (`7g+C2`) | **`B8 + A2_supcon`** | **Net Reduction vs `7g`** |
|---|---:|---:|---:|---:|
| `GLM → Claude` | 66 | 64 | **49** | **`-17` (`-25.8%`)** |
| `Claude → GLM` (reverse collateral) | 18 | 21 | **17** | **`-1` (improved!)** |
| `Kimi → OpenAI` | 24 | 22 | **19** | **`-5` (`-20.8%`)** |
| `Kimi → Claude` | 9 | 8 | **7** | **`-2` (`-22.2%`)** |
| `GPT-5.6 sol/terra → luna` | 27 | 27 | **19** | **`-8` (`-29.6%`)** |
| `Claude Opus 4.8 → 4.6` | 14 | 13 | **9** | **`-5` (`-35.7%`)** |
| `Gemini 3.8 ↔ 3.7` | 36 | 35 | **34** | **`-2` (`-5.6%`)** |
| **Per-Class Recall Highlights** | `glm-5.3`: `0.14`, `glm-flash`: `0.10`, `kimi`: `0.24`, `opus-4-8`: `0.30`, `gpt-sol`: `0.28` | `0.18 / 0.12 / 0.28 / 0.32 / 0.30` | **`0.18 / 0.18 / 0.32 / 0.46 / 0.38`** | **`+4 / +8 / +8 / +16 / +10 pp`** |

---

## 2. Core Scientific Findings, Mathematical Mechanisms & Counterexamples

### Finding 1: Why `B8 + A2_ctrl_random_neg_supcon` Stacked Super-Additively (`+13` + `+21` → `+35` Net Hits, `-0.0631 LL`)

1. **Exact Forensic Replay of `B8 = 7g + C2` (`astra0_c2_replay.json`, Sol-verified to `7.2e-15`)**:
   - `C2` (lexical/style multi-prototype patch MaxSim) moved `7g` from `371` to `384` hits (`+13` net: `25` rescued, `12` spoiled; `3×3` row-state transition matrix `[[359,9,3],[21,277,4],[4,3,220]]`).
   - **100% of `C2`'s net gain was within-family sibling resolution**: `within_family_errors` dropped `302 → 289 (-13)` while `cross_family_errors` stayed unchanged at `227` (`family_hits = 673` identically).
   - **88.9% of `B8`'s `+0.0357` LL cost (`+28.57` out of `+32.13` total `ΣΔLL`) came from temperature dilution on the 359 already-correct high-confidence rows** (margin quartile `Q4` alone accounted for `+10.83`), NOT confident mistakes.
2. **Orthogonal Cross-Family Breakthrough from Frozen 4-Backbone Multi-Layer Representations (`A2`)**:
   - Extracting single-passage, unpadded (`batch_size=1, padding=False`, `repeat_parity = 0.0`) penultimate/multi-layer embeddings from **4 complementary frozen backbones** (`ModernBERT-large` `9216d` + `DeBERTa-v3-large` `9216d` + `Qwen3-8B-Base` `36864d` + `Qwen3-14B-Base` `46080d`) gave a **zero-fine-tuning linear probe (`A2_ctrl_flat_ce_frozen`)** scoring **`0.390000 BA / 1.740286 LL`** standalone — beating `B03_D2` (`0.3311`) by **`+5.89 pp` (`p=0.999`)** and beating the **entire 7-group baseline on standalone LL (`1.7403` vs `1.7618`)**, with standalone `kimi-k3` recall **`0.42` (`+18 pp`)** and `glm-5.3-flash` **`0.22` (`+12 pp`)**.
   - Training a lightweight projection MLP with **cross-prompt SupCon + CE (`A2_ctrl_random_neg_supcon`)** produced sharper, cross-family-discriminative logits: `7g + A2_supcon` achieved **`0.435556 BA (+2.33 pp, +21 hits)`** and **`1.665540 LL (-0.0963 LL, 100% draws improved)`**, slashing cross-family errors `227 → 210 (-17)`.
3. **Super-Additive Combination**:
   - In the pre-declared equal 9-voter log-pool `B8 + A2_supcon`, `C2`'s within-family local patch geometry (`-13` within) and `A2_supcon`'s 4-backbone cross-family separation (`-17` cross) + probability sharpening (`-0.0963` LL) reinforced each other: **`406/900` hits (`+35` net > `13 + 21 = 34`), `5/5` folds > `7g`, `p = 0.9985`**, while completely reversing `C2`'s temperature dilution to **`1.698715 LL` (`-0.0631` vs `7g`, `-0.0988` vs `B8`)**.

### Finding 2: A Unifying Empirical Law on Prompt Deconfounding Across Four Independent Controlled Experiments

Variance decomposition on `P1` (`137 × 18`) confirmed **`33.6×–48.3×` topic-over-author variance dominance** in TF-IDF, and raw Official-vs-External source probe AUC on frozen neural embeddings was **`0.910–0.994`**. Yet across **four strictly matched treatment-vs-control experiments**, aggressive within-prompt removal exhibited a **capacity-dependent tradeoff**:

1. **Unbounded Full Whitening (`W_shrink = M^(-1/2)`) vs Bounded Soft-NAP (`A = I - 0.75 Σ (λ_j/(λ_j+v_j)) u_j u_j^T`, σ ∈ [0.25, 1.0])**:
   - Unbounded `W_shrink` crushed source-probe AUC (`0.91–0.99 → 0.56–0.70`), proving genuine domain deconfounding, **but** amplified near-null tail directions (up to ~80×) and combined with 10× harsher L2 penalty (`2e-3` vs `2e-4`) collapsed standalone BA (`0.3900 → 0.3333`) and LL (`1.740 → 2.677`).
   - Astra-1's **Bounded Soft-NAP** (`R07-NP`) completely eliminated tail amplification: standalone LL improved by **`-0.52` to `-0.64`** (`2.42–2.54 → 1.897`), and **`B8 + NP_ctrl_whole_only`** reached **`0.433333 BA` (`390` hits, `+2.11 pp`, `p = 0.996`, `5/5` folds > `7g`, `within = 280` — lowest within-family error count among all `7g`/`B8`-based ensembles!)** while cutting `B8`'s LL by `-0.0128`.
2. **Same-Prompt Hard Negatives / Matched Grouping vs Cross-Prompt / Shuffled Grouping**:
   - **On fixed-feature MLP (`Track A2`)**: `random_neg_supcon` (`+B8: 406 hits / 1.6987 LL`) beat same-prompt `hardneg_supcon` (`+B8: 381 hits / 1.7140 LL`) by **`+25` net hits**.
   - **On LoRA `DeBERTa-v3-large` (`Astra-1 R07-SR`, Sol-verified identical 492+20 CE batch schedule across arms!)**: `shuffled` (`standalone 312`, `+B8 res_off: 394 hits / 0.4378 BA / 1.7635 LL`) beat `matched` (`standalone 279`, `+B8 res_off: 388 hits / 0.4311 BA / 1.7714 LL`) by **`+6` hits** on `B8` and **`+33` hits** standalone!
   - **On Full-Backbone `ModernBERT-large` (`Track A2-GPU`) — The Key Exception**: `matched_pccfe` (`+7g: 385 hits / 1.7160 LL`, `+B8: 388 hits / 1.7420 LL`) **decisively beat BOTH** `flat_ce` (`+7g: 374`, `+B8: 379`) AND `shuf_pccfe` (`+7g: 371`, `+B8: 375`) by **`+13–14` net hits**!
   - **Mechanistic Working Hypothesis (consistent with Dev comparisons)**: High-capacity full-model fine-tuning (`ModernBERT-large` 395M all params) may overfit prompt topics under `flat_ce`, so moderate `beta = 0.50` same-prompt PC-CFE removes topic shortcuts on Dev. Conversely, lower-capacity adapters/heads (`DeBERTa` top-8 LoRA, `A2` MLP) underfit on Dev when forced to cancel every within-prompt stylistic contrast; for them, cross-prompt / shuffled conditional regularization improves margins without erasing cross-topic stylistic cues. (Direct causal attribution of topic memorization vs optimization variance remains a working hypothesis for future study.)

### Finding 3: Clean Mechanistic Falsifications (Honest Negative Results)

Every pre-registered falsification gate worked as intended — no negative branch was rescued post-hoc:

1. **`R07-CT` (Punctuation-Boundary Conditional Likelihood Curvature across `Qwen3-1.7B/8B/14B + SmolLM2-1.7B`) — FALSIFIED & CLOSED**:
   - Implementation verified rock-solid: 20-prompt P1 gate passed (`99.28%` common byte coverage, `85.28%` multi-punct passages, `98.14%` permutation movement); all 4 causal LM 4,133-row extractions passed with `0.0` repeat parity; 5-fold cold-reload parity `0.0`.
   - **Result**: `CT_primary_on_B8` = **`0.381111 BA` (`343` hits, `-41` vs `B8`, `LL 1.8109`)**, worse than its own within-passage permuted-tag control `CT_ctrl_permuted_on_B8` (`0.394444 BA`, `355` hits). `GLM→Claude` dropped only `-2` (`64→62`) while `Claude→GLM` worsened `+3` (`21→24`) and un-gated `±0.35` logit shifts cost **`-39` net hits** on non-GLM/Kimi classes. Drop-one ablation confirmed `Portfolio_NP_CT_SR` (`350`) jumped `+38` hits to `388` upon dropping `CT`.
2. **`R07-NP` Late-Interaction Neural Patches on top of `B8` — MECHANISM FALSIFIED ON `B8`**:
   - Standalone, `NP_real_patches` (`301` hits / `0.3344 BA`) genuinely beat `NP_ctrl_scrambled_spans` (`286` hits, `+1.67 pp, p=0.947`) and `NP_ctrl_whole_only` (`294` hits, `+0.78 pp`), proving local spans carry real authorial signal.
   - However, when added to `B8 = 7g + C2`, `NP_ctrl_whole_only` (`390` hits, `1.7847 LL`) outperformed both `NP_ctrl_scrambled_spans` (`387`) and `NP_real_patches` (`383`). On Dev, the observed ensemble gain over `B8` came from **Bounded Soft-NAP whole-passage spherical prototypes** rather than neural patch interaction (consistent with redundancy against lexical patch prototypes `C2`).
3. **`R07-SR` Inference-Time Mass-Preserving Sibling Residual (`r`) — MECHANISM FALSIFIED ON `B8` BLENDS**:
   - Family-mass conservation held to at most **`1.80e-7`** FP64 across all 10 trained folds (`3.33e-16` in unit tests).
   - Switching OFF the sibling residual `r` at inference (`residual_off` replay from the exact same checkpoint) **improved BOTH `B8` blends** (`matched`: `387 → 388`; `shuffled`: `387 → 394` = `0.4378 BA`) and improved `matched` standalone (`279 → 286`), while reducing `shuffled` standalone (`312 → 305`). Thus `R07-SR` failed Astra-1's `≥ 6` net-hit gate over `B8` and its matched-arm incremental sibling rescue gate; the ensemble value (`-0.030` to `-0.034 LL` over `B8`) came from the regularized DeBERTa LoRA trunk (`z`) rather than the inference-time residual `r`.
4. **`Track C1` Decontented Style & Format Stress Test**:
   - Masking 61.2% content words (`C1_decontented_style_only`) retained **`0.2178 BA`** vs **`0.1589 BA`** for matched-rate random masking (`+5.89 pp`). Under aggressive quote/dash/punctuation normalization (`format_stress_normalize`), `C1_decontented` dropped `0.2178 → 0.1811` (`-3.67 pp`, retaining `83.2%` of raw BA / `77.4%` above chance; note format normalization also perturbs whitespace/tokenization, so this measures sensitivity rather than a strict causal decomposition).

---

## 3. Infrastructure, Budget & Safety Verification

- **Incremental Paid Cloud Spend**: **`$0.00`**. On `2026-12-10 22:27 CST`, after pulling all 93 remaining lightweight files (`132.37 MB`) and verifying **389/389 SHA-256 digests (`audit_status = PASS`)** across 245 manifests (`pulled_volume_sha256_audit.json`), Volume `whatsllm-r06-cache` on `modal_new_01` was deleted and audited to **0 containers, 0 apps, 0 volumes, 0 dicts, 0 queues, 0 NFS, 0 secrets**. Backup profile `zhangwb1972` was verified read-only (`0` containers/apps; historical `neurogolf-data` untouched).
- **Remote 8×L40 Safety**: Strictly respected zero-delete policy, `~/文档/WLLM/` isolation, and allowlist `GPU 0, 1, 2, 4` (`3, 5, 6, 7` never touched). Note: `GPU 4` exhibited a reproducible `cudaErrorLaunchFailure` under DeBERTa-v2 backward kernels and was bypassed cleanly by migrating `shuffled` folds `3–4` to `GPU 1`. Final post-run check confirmed `tmux ls = NONE` and `GPU 0, 1, 2, 4` all back at idle `448 MiB / 0%`.
- **Quota & Astra Discipline**: `GPT-6.2 Astra` was invoked **exactly once** (`Astra-1` design memo; ~36% 5h / ~6% weekly on `oai_acct_3`), then strictly conserved per user directive (`0` extra Astra calls). All 7 atomic implementation modules + fixes (`Order 0, 1a, 1b, 2a, 2b, 3, 4`) ran on `GPT-6 Luna Max`, and independent read-only audits ran on `GPT-6.2 Sol (high)`, leaving healthy buffers (`oai_acct_3`: `37%` 5h / `40%` weekly; `google_acct_1`: `62%` 5h / `61%` weekly).

---

## 4. Candidate Portfolio & Honest Selection Caveats

All qualified candidates are cataloged in [`CANDIDATES.json`](CANDIDATES.json) (retaining `7g` baseline, `B8` ultra-lightweight CPU add-on, `B8 + NP_ctrl_whole_only` lightweight encoder candidate, `B8 + DeBERTa_SR_shuf_off` single-GPU strong encoder candidate at `0.4378 BA`, `7g + A2_supcon` Log-Loss champion at `1.6655 LL`, and `B8 + A2_supcon` overall BA champion at `0.4511 BA / 1.6987 LL`).

**Honest Selection-Bias & Promotion-Gate Caveats**:
1. **Dev Shortlist vs Strict Astra-1 B8-Relative Portfolio Gate**: Although `B8 + A2_ctrl_random_neg_supcon` (`406/900 = 0.4511 BA`) strongly passes all `7g`-relative gates (`ΔBA = +3.89 pp`, 95% CI `[+1.44, +6.33] pp`, `p = 0.9985`, `5/5` folds, `ΔLL = -0.0631`, `hits >= 396`), its **`B8`-relative 95% prompt-cluster CI slightly crosses zero (`[-0.0011, +0.0489]`, `p = 0.968`, `ΔLL = -0.0988`)**, so `metrics.csv` transparently records `promotion_rule_pass = False` on Astra-1's strict prospective `B8`-relative portfolio gate. Every predictor in the 65-row panel is therefore a **Dev-selected research candidate**, subject to multiple-comparison winner's curse across 65 evaluated predictors on 50 Dev prompts.
2. **`B8 + A2_supcon` includes `Qwen3-14B-Base` frozen embeddings**: while single-pass extraction took only `4.7 min` on one 46 GB L40 (`~75 min` estimated for 4,000 test passages on Kaggle `2×T4`, well inside 9h), `14B` BF16 weights (`~28 GB`) require `2×T4` sharding or 4-bit quantization on Kaggle. For single-16GB-GPU safety without 14B dependencies, **`B8 + ctrl_deberta_shuffled_res_off` (`0.4378 BA / 1.7635 LL`, `3.80 GiB` VRAM)** and **`B8 + ctrl_whole_only_softnap` (`0.4333 BA`, `5/5` folds, `1.7 GiB` VRAM)** are immediately single-GPU-ready.
3. No Holdout or Lockbox evaluation was performed; all artifacts remain `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`.
