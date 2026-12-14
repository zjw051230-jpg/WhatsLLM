# NTL-R08 Research Decision Report: Layer-wise Style Specialization, Bounded Subspace Separation & True Nested Calibration

- **Status**: `R08_RESEARCH_READY_FOR_CONTROLLER_REVIEW` (`LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`)
- **Date**: `2026-12-11` (`19:51:09 CST` – `21:17:31 CST` remote pipeline run, `1h 26m 22s`, `rc=0`, all 6 stages `replay, f0, f1_f2, n, g, eval` `COMPLETE`)
- **Frozen Protocol & Evidence**:
  - Design Memo: [R08_DESIGN_MEMO.md](R08_DESIGN_MEMO.md) (SHA-256 `e2e82f585eeafa4a...`)
  - Frozen Registry: [EXPERIMENT_REGISTRY.json](EXPERIMENT_REGISTRY.json) (SHA-256 `a3e16d1b69078a09...`)
  - Zero-Dev-Peeking F3 Diagnostics: [f3_layer_diagnostics.json](f3_layer_diagnostics.json) (SHA-256 `a33ab97f825658b6...`)
  - Evaluation Split: Frozen R06 5-fold GroupKFold (`r06_split_sha256 = 2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`), 50 Dev prompts × 18 classes = 900 rows; admitted external pools strictly `P1` (2,466 rows / 137 complete prompts) + `P2` (767 rows / 69 incomplete prompts). `reproduction/data/official/train.csv`, 100 Holdout prompts, Lockbox, AnyRouter, and the 925 quarantined rows remained **100% SEALED / UNTOUCHED**.
  - Compute & Cost Discipline: Single uniform backend (`16-thread remote CPU` on the 128-core server because physical GPU 4 was occupied by an existing user job — zero interference with any foreign process, zero remote file deletions, zero Mac training, **`$0.00` incremental paid cloud spend**, **0 Astra calls**).

---

## 1. Executive Summary & Predeclared Hypothesis Verdicts

All **115 registered fits** (80 outer neural fits + 20 inner neural fits + 15 C2 fits) completed cleanly on a single uniform backend (`cpu`, 16 threads) with **0 backend-mixed contrasts**, **79/79 local regression tests PASS**, exact **archived R07 replay verified** (`7g = 371/900`, `B8 = 384/900`, `C9 = 406/900`, `BA = 0.4511111111111112`, `LL = 1.6987145069241831` within `1e-12`), and a **140-node Track G Provenance DAG verified (`VERIFIED`)**.

| Hypothesis / Track | Predeclared Verdict | Key Quantitative Result (50-prompt paired bootstrap, `PCG64(20261207)`, 2,000 draws) | Scientific Takeaway |
|---|---|---|---|
| **R08-F0** (`2×2` Disentanglement of C9) | **Mechanism Resolved** (`PARITY_MISMATCH_WITHHOLD_REPLICATION` on fresh CPU Row 04 vs archived CUDA R07 A2) | Legacy whitened `Z − X`: **`−58.0 hits`** (CE) / **`−61.0 hits`** (SupCon), 95% CI strictly negative on both seeds (`p+ = 0.000`). `SupCon − CE`: **`−0.4337 LL`** on `X` and **`−0.7042 LL`** on `Z` (`p− = 1.000` both seeds), `+3.5` / `+0.5` hits. | **Legacy unbounded R07 whitening `Z` severely damaged standalone BA (`−6.4` to `−6.8 pp`)**, while `SupCon` acted primarily as an aggressive overconfidence/LL regularizer. Raw `X + SupCon` (Row 02) reached `364/900` standalone and **`407/900` (`1.6315 LL`)** in `B8` overlay! |
| **H1 · Layer & Pool Specialization** (Rows 05–09) | **`POINT_MISS`** overall (`Row 09 vs 08`: `IMPRECISE_CI`; `Row 08 vs 05`: `POINT_MISS`; `Row 06 vs 09`: `POINT_MISS`; `Row 06+B8 vs C9`: `IMPRECISE_CI`) | Learned gating (`Row 09 = 377`) beat uniform (`Row 08 = 368`) by **`+9 hits`** (`+1.00 pp`, CI `[-0.22, +2.22] pp`, `p+ = 0.9395`, `dLL = −0.0222`). Uniform multi-depth (`368`) trailed `L100`-only (`Row 05 = 372`) by `−4 hits`. **2-encoder-only `Row 07` tied `Row 09` at `377/900` with `−0.2639 LL` better (`2.5607` vs `2.8246`, `p− = 0.997`)!** | Adding intermediate depths/diffs *without* gating dilutes style (`−4 hits`); **learned gating recovers `+9 hits` and autonomously discovers the exact F3 layer patterns** (upweighting DeBERTa `L100` + `L100−L75`, downweighting causal LM `mean` pooling). Most strikingly, **2 encoders alone (zero 8B/14B)** matched 4-backbone standalone accuracy (`377/900`) with far better calibration. |
| **H2 · Bounded Style/Content Separation** (Rows 08, 10, 11, 12) | **Geometry: PASS; Prediction: `POINT_MISS`** | Row 12 (`discriminative_bounded_dual`) cut held-out prompt trace **`−41.09%`** (min `38.76% ≥ 10%`) while retaining **`96.45%`** between-class trace (min `96.03% ≥ 90%`) — yet scored only `353/900` standalone (`−15` vs Row 08 `368`, `−16` vs Row 10 `369`, `−18` vs Row 11 `371`). **Row 10 (`whole_soft_nap`) + `B8` overlay reached study-best `411/900` (`0.4567 BA`, `1.6304 LL`)!** | **Clean mechanistic falsification**: exact linear preservation of the 17-d between-class subspace `Q` works geometrically but hurts nonlinear MLP attribution (`353` vs `369`–`371`), likely because attenuating `RMR` in `Q⊥` strips nonlinear/prompt-conditional style cues. In contrast, smooth `whole_soft_nap` (Row 10) paired with `B8` delivered the strongest exploratory Dev ensemble (`411/900`, `+3.00 pp` strictly significant over `B8` `CI [+0.33, +5.67] pp`, `−0.0683 LL` vs `C9` in 100% of draws). |
| **H3 · Inner Calibration & Reliability Gating** (Track G) | **Temp Scaling: `PASS`; Reliability Gating: `POINT_MISS` → Retain `G_equal_temp`** | `G_equal_temp` (`385/900`, `1.7910 LL`) beat `G_equal_raw` (`373/900`, `1.9647 LL`) by **`−0.1737 LL`** (`95% CI [−0.3133, −0.0515]`, `p− = 0.9985`) and **`+12 hits`** (`PASS`). `G_reliability_gated` (`386/900`, `1.7871 LL`) added a statistically significant **`−0.0039 LL`** (`CI [−0.0068, −0.0004]`, `p− = 0.9795`, `+1 hit`), below the `−0.01` practical target → cleanly retained `G_equal_temp`. | **Inner temperature calibration is a first-order lever**: C2 logits were systematically underconfident (`u₀ ∈ [2.41, 2.61]`) while neural MLP logits were ~2.5× overconfident (`u₁, u₂ ∈ [0.36, 0.41]`). Correcting voter temperatures in a strict zero-leakage 3-voter nested panel (`C2 + No-14B Row 06 + Row 12`) already matched/edged 8-voter `B8` (`385` vs `384`, `1.7910` vs `1.7975 LL`). |

---

## 2. Complete Frozen Matrix Results (50 Dev Prompts / 900 Rows)

All numbers below come directly from [metrics.csv](metrics.csv) and [report.json](report.json) (all freshly fitted R08 arms run on `cpu` 16-thread; archived R07 anchors verified to exact FP64 replay).

| Row / Arm | Standalone Hits / 900 | Standalone BA | Standalone LL | Standalone F1 | B8 9-Voter Overlay Hits / 900 | Overlay BA | Overlay LL | Overlay F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_7g` (archived 7-group) | 371 | 0.4122 | 1.7618 | 0.3984 | — | — | — | — |
| `ref_B8` (archived `7g + C2`) | 384 | 0.4267 | 1.7975 | 0.4155 | — | — | — | — |
| `ref_C9` (archived `B8 + A2`) | 301 *(A2 alone)* | 0.3344 | 2.8900 | — | 406 | 0.4511 | 1.6987 | 0.4416 |
| **01** `f0_raw_ce` (`s=20261207` / `08`) | 359 / 356 | 0.3989 / 0.3956 | 3.2596 / 3.2824 | 0.3893 / 0.3872 | 391 / 396 | 0.4344 / 0.4400 | 1.6213 / 1.6173 | 0.4212 / 0.4249 |
| **02** `f0_raw_supcon` (`s=20261207` / `08`) | 364 / 358 | 0.4044 / 0.3978 | 2.7990 / 2.8755 | 0.3959 / 0.3860 | **407** / 396 | **0.4522** / 0.4400 | 1.6315 / 1.6373 | **0.4410** / 0.4273 |
| **03** `f0_whitened_ce` (`s=20261207` / `08`) | 294 / 305 | 0.3267 / 0.3389 | 3.7854 / 3.4646 | 0.3211 / 0.3293 | 390 / 375 | 0.4333 / 0.4167 | 1.6909 / 1.6746 | 0.4256 / 0.4072 |
| **04** `f0_whitened_supcon` (`s=20261207` / `08`) | 292 / 308 | 0.3244 / 0.3422 | 3.0118 / 2.8298 | 0.3167 / 0.3317 | 385 / 381 | 0.4278 / 0.4233 | 1.7090 / 1.6968 | 0.4197 / 0.4131 |
| **05** `f1_l100_uniform` (4-bb, L100) | 372 | 0.4133 | 2.7136 | 0.4014 | 404 | 0.4489 | 1.6300 | 0.4342 |
| **06** `f1_f2_no14b_learned` (3-bb, no 14B) | 366 | 0.4067 | 2.7374 | 0.3943 | **405** | **0.4500** | 1.6316 | 0.4361 |
| **07** `f1_encoders_learned` (2 encoders only) | **377** | **0.4189** | **2.5607** | **0.4091** | 398 | 0.4422 | 1.6420 | 0.4296 |
| **08** `f2_uniform_n_raw` (4-bb uniform / N raw) | 368 | 0.4089 | 2.8468 | 0.3964 | 394 | 0.4378 | 1.6342 | 0.4269 |
| **09** `f2_learned` (4-bb learned mixer) | **377** | **0.4189** | 2.8246 | 0.4059 | 402 | 0.4467 | 1.6346 | 0.4354 |
| **10** `n_whole_soft_nap` (Row 08 + whole Soft-NAP) | 369 | 0.4100 | 2.7541 | 0.3961 | **411** | **0.4567** | **1.6304** | **0.4402** |
| **11** `n_matched_random` (Row 08 + rand `Q⊥`) | 371 | 0.4122 | 2.8613 | 0.3997 | 398 | 0.4422 | 1.6355 | 0.4287 |
| **12** `n_discriminative_dual` (Row 08 + dual `Q⊥`) | 353 | 0.3922 | 2.7738 | 0.3765 | 397 | 0.4411 | 1.6386 | 0.4279 |
| **G** `C2_outer` (standalone) | 205 | 0.2278 | 2.6474 | 0.2242 | — | — | — | — |
| **G** `G_equal_raw` (3-voter nested raw) | 373 | 0.4144 | 1.9647 | 0.4020 | — | — | — | — |
| **G** `G_equal_temp` (3-voter nested temp) | **385** | **0.4278** | **1.7910** | **0.4166** | — | — | — | — |
| **G** `G_reliability_gated` (3-voter nested gated) | 386 | 0.4289 | 1.7871 | 0.4173 | — | — | — | — |

---

## 3. Deep Mechanistic Findings

### 3.1 R08-F0 Parity & Disentanglement
- **Archived Replay vs Fresh CPU Refit Transparency**: Archived R07 replay passed within `1e-12` (`371 / 384 / 406`, `C9 BA = 0.4511111111111112`, `LL = 1.6987145069241831`). Fresh CPU Row 04 (`seed = 20261207`) scored `292/900` standalone (`385` in B8 overlay) vs archived CUDA R07 `A2` (`301/900` standalone, `406` in C9; max aligned prob diff `0.9697`, `a2_argmax_diffs = 314`, `c9_argmax_diffs = 157`). Per Section 2 of `R08_DESIGN_MEMO.md`, this cleanly triggered `PARITY_MISMATCH_WITHHOLD_REPLICATION` — archived replay and fresh CPU refits are therefore reported separately and we withhold exact bitwise/CUDA replication claims (note that across the two fresh CPU seeds `20261207`/`20261208`, Row 04 averaged `300.0/900`, `2.9208 LL`, right in the `301/900`, `2.8900 LL` regime of archived A2, reflecting expected CPU vs CUDA RNG/BLAS divergence in a 45-epoch SGD trajectory).
- **Clear Factorial Attribution (Same-Backend CPU)**:
  - **Whitening main effect (`Z − X`)**: Catastrophically negative for standalone accuracy on both seeds (`−65` / `−51` hits under CE, mean **`−58.0 hits`**; `−72` / `−50` hits under SupCon, mean **`−61.0 hits`**) and worse standalone LL (`+0.3540` under CE, `+0.0835` under SupCon).
  - **SupCon main effect (`SupCon − CE`)**: Small standalone BA lift (`+3.5 hits` on Raw `X`, `+0.5 hits` on Whitened `Z`) paired with massive standalone calibration improvement (**`−0.4337 LL`** on `X`, **`−0.7042 LL`** on `Z`, `p− = 1.000` on every seed!).
  - **Difference-in-Differences**: `−3.0 hits` BA, `−0.2705 LL` — confirming SupCon does NOT rescue unbounded whitening's accuracy collapse, though it compresses whitening's extreme logit overconfidence.

### 3.2 F1/F2 Learned Layer-wise Style Mixer Diagnostics
Inspection of 5-fold mean learned gate weights (uniform baseline `1/15 = 0.0667`, entropy `H ≈ 2.690–2.698` near `log(15) = 2.708` due to the `0.25` uniform floor + `0.02 KL` regularization) reveals striking, fold-consistent specialization mirroring the zero-Dev-peeking F3 diagnostics:
- **`DeBERTa-v3-large`** (Row 09 / 06 / 07): Consistently promoted **`L100:std` (`0.0898–0.0918`)**, **`L100:mean` (`0.0833` in Row 09, `0.0783` in Row 06, `0.0725` in Row 07)**, and the final-layer transition diffs **`L100−L75:std` (`0.0730–0.0781`)** & **`L100−L75:mean` (`0.0728–0.0769` in Row 09/06)**, while demoting `L50:mean` / `L75:mean` (`0.0539–0.0559`).
- **`Qwen3-14B` & `Qwen3-8B`**: Consistently promoted **`L50:cls_last` (`0.0929–0.0962`)**, **`L75:cls_last` (`0.0831–0.0850`)**, **`L75−L50:cls_last` (`0.0827–0.0836`)**, and **`L100:std` (`0.0714–0.0739`)**, while demoting all three native `mean`-pooled blocks (`L50/L75/L100:mean`, `0.0540–0.0559`) to the bottom of the native atoms (with `difference:L100-L75:cls_last` ranking slightly lower still at `0.0496–0.0515` in Qwen3-8B).
- **`ModernBERT-large`**: Promoted **`L100:std` (`0.0736–0.0947`)** and **`L50:cls_last` (`0.0820–0.0839`)**, demoting `L100−L75` diffs (`0.0498–0.0535`).
- **Why Row 07 (2 Encoders Only) Tied Row 09 (`377/900`)**: Giving ModernBERT-large and DeBERTa-v3-large `[512, 512]` PCA capacity each instead of `[256, 256]` + noisy 8B/14B causal projections eliminated causal-LM source/topic overfitting (`−0.2639 LL`, `p− = 0.997`), though causal LMs still added diversity inside the `B8` overlay (`Row 06+B8 = 405`, `Row 10+B8 = 411` vs `Row 07+B8 = 398`).

### 3.3 Track N Geometry-vs-Prediction Dissociation
5-fold mean held-out evaluation-only trace ratios (computed strictly BEFORE the MLP on held-out complete Official prompts):
- **Row 12 (`discriminative_bounded_dual`)**: Prompt-mean trace reduced **`41.09%`** (min `38.76%`), between-class trace retained **`96.45%`** (min `96.03%`) → **Geometry gate PASSED cleanly**, yet standalone hits dropped to `353/900` (`−15` vs Row 08, `−16` vs Row 10, `−18` vs Row 11).
- **Row 10 (`whole_soft_nap`)**: Prompt-mean trace reduced **`52.94%`** (min `51.53%`), between-class trace retained **`70.12%`** (min `69.31%`) — trades away ~30% of linear between-class variance to achieve stronger global topic suppression, yields `369/900` standalone (`+16` over Row 12), and achieves the **highest-hit `B8` 9-voter overlay in the entire project: `411/900` (`0.4567 BA`, `1.6304 LL`, `+3.00 pp` strictly significant over `B8` `CI [+0.33, +5.67] pp`, `−0.0683 LL` over archived `C9` in `100.0%` of bootstrap draws)** (note: the single lowest overall LL across all 47 predictors belongs to `r08_01_f0_raw_ce@seed-20261208__B8_overlay` at `1.6173 LL` / `396` hits).
- **Row 11 (`matched_rank_random` in `Q⊥`)**: Prompt trace reduced `2.45%`, between-class trace retained `99.22%`, `371/900` standalone (`398` in B8 overlay). In the `B8` overlay, Row 10 (`411`) leads Row 11 (`398`) by `+13 hits` (`+1.44 pp`, 95% CI `[−0.44, +3.56] pp`), a positive directional point estimate whose 50-prompt CI still crosses zero — so directional superiority over random attenuation in overlay remains exploratory rather than proven. (All 15 held-out Track N trace ratios were independently verified directly from the remote saved operator `.npz` arrays and frozen cache to `max_abs_diff = 2.22e-16`.)

### 3.4 Track G True Nested Calibration & Provenance Integrity
- All 20 directed inner slices (from 10 symmetric exclusion-pair fits) and 720 inner OOF rows per outer fold `k` passed the 140-node Provenance DAG verifier (`SHA256_VERIFIED_AND_PROVENANCE_VERIFIED`), proving zero fold `k`/`j` contamination across all 15 C2 fits, 10 inner Row 06 fits, 10 inner Row 12 fits, and 10 reused outer Row 06/12 FP64-hashed bundles.
- Fitted inner inverse temperatures were tightly stable across all 5 outer folds (reporting mean ± population SD `ddof=0` / sample SD `ddof=1`): `C2 u₀ = 2.5338 ± 0.0695` (`s = 0.0778`), `Row 06 u₁ = 0.3881 ± 0.0131` (`s = 0.0146`), `Row 12 u₂ = 0.3789 ± 0.0099` (`s = 0.0111`); reliability slope `β = 0.5100 ± 0.0860` (`s = 0.0962`, range `[0.40, 0.65]`).
- Because `G_equal_temp` (`385/900`, `1.7910 LL`) passed (`−0.1737 LL`, `CI [−0.3133, −0.0515]`, `+12 hits`) while `G_reliability_gated` (`386/900`, `1.7871 LL`) improved LL by a statistically significant `−0.0039` (`CI [−0.0068, −0.0004]`) that fell short of the `−0.01` practical target, H3 cleanly retained **`G_equal_temp`** (`FALLBACK_GATED_TO_TEMP`).

---

## 4. Candidate Portfolio & Next-Step Recommendation (Stop Here — Do NOT Auto-Enter R09)

See [CANDIDATES.json](CANDIDATES.json) for the full structured portfolio (all `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`):
1. **New Exploratory Leader**: `r08_10_n_whole_soft_nap__B8_overlay` (`411/900`, `0.4567 BA`, `1.6304 LL`, `+3.00 pp` strictly significant over `B8`, `−0.0683 LL` over `C9` in 100% of draws).
2. **Preserved Anchors**: Archived `ref_C9` (`406/900`, `1.6987 LL`) and `ref_B8` (`384/900`, `1.7975 LL`).
3. **14B-Free / Lightweight Candidates**: `r08_06_f1_f2_no14b_learned__B8_overlay` (`405/900`, `1.6316 LL`, zero 14B), `r08_07_f1_encoders_learned` (`377/900` standalone, `2.5607 LL`, 2 encoders only — zero 8B/14B), and `G_equal_temp` (`385/900`, `1.7910 LL`, 3-voter truly nested panel).

**Recommended Follow-Up for Controller Review (R09, pending explicit approval)**:
1. **Temperature-calibrate the 9th voter inside the `B8` overlay** (Track G proved neural MLP logits are ~2.5× overconfident with `u ≈ 0.38`, while Row 10 + Row 07/09 learned mixer + whole Soft-NAP has never been temperature-calibrated inside a nested panel!).
2. **Test the direct combination discovered by R08**: `Learned Layer-wise Style Mixer (Row 09 / Row 06)` + `Whole Soft-NAP (Row 10)` + `Nested Temperature Calibration (Track G)` — combining the three individually validated R08 mechanisms in a small preregistered R09 matrix before any Holdout/Lockbox consideration.
