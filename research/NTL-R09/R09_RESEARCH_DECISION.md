# NTL-R09 Research Decision Memo

> **Status**: `R09_RESEARCH_READY_FOR_CONTROLLER_REVIEW` · **Scope**: `LOCAL_RESEARCH_ONLY` · **Submission Clearance**: `NOT_SUBMISSION_CLEARED` · **Holdout / `train.csv` / Lockbox**: `SEALED (0 accesses)` · **Cloud Spend**: `\$0.00` · **Auto-Enter R10**: `DISABLED (HARD STOP)`

---

## 1. Executive Decision

**Decision: RETAIN `r08_Row10_B8` (`411/900`, `45.67% BA`, `1.630415 LL`) as the incumbent local research anchor. Do NOT promote any NTL-R09 predictor over `r08_Row10_B8`, and do NOT unseal Holdout or auto-enter R10.**

Tracks **A**, **C**, **D** (including both Astra innovations **`R09-A06`** and **`R09-C05`**) and the nested 3-track panel (**`G_r09_3voter`**) executed end-to-end on the remote 8×L40 host, while **Track B** executed its 36-target GPU 4 KV-cached pilot and stopped cleanly at its pre-registered runtime cap (`CAP_REFUSED / PILOT_STOPPED`). Total active remote compute across all stages was **`8,958.04s` (`2.49h`)** at `\$0.00` cloud spend with zero foreign-process interference (`98` local tests PASS/1 remote-cache skip; `15/15` remote real-cache tests PASS; `GPT-6.2 Sol high` independently replayed all `81` predictors, `1,458` per-class rows, `81` confusion matrices, and `345` paired bootstrap contrasts from pulled Parquet files with exact integer matches and max FP64 delta `8.88e-16`).

- **Practical Confirmation Gate (`>= 420 hits`, `>= +9 hits`, `dLL <= +0.02`)**: **`0 / 75` R09 predictors passed**.
- **Strong Evidence Gate (`>= 423 hits`, paired 95% BA CI lower bound `> 0`)**: **`0 / 75` R09 predictors passed**.
- **Best R09 Predictor Overall**: **`R09-D04__B8_overlay@seed-20261207`** (`406/900`, `45.11% BA`, `1.634115 LL`) — ties `ref_C9` (`406/900`, `1.698715 LL`) with **`-0.0646` better log-loss** and beats `r08_Row06_B8` (`405`), but trails `r08_Row10_B8` (`411/900`, `1.630415 LL`) by **`-5 hits` (`95% CI [-19, +8]`, `dLL = +0.003700`)**.
- **Frozen Primary Contrast (`R09-D04_temp__B8_overlay@seed-20261207` vs `r08_Row10_B8`)**: **`397/900` (`44.11% BA`, `1.746975 LL`) vs `411/900` (`45.67% BA`, `1.630415 LL`)** -> **`-14 hits` (`95% CI [-31, +2]`, `frac_neg = 0.9395`, `dLL = +0.116560`)**.

---

## 2. Master Scoreboard (Frozen Dev-50, 900 Rows, 50 Prompts)

| Predictor | Track / Role | Hits / 900 | BA-18 | 6-Fam Acc | Log Loss | `dHits` vs `Row10+B8` (95% CI) | `dLL` vs `Row10+B8` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`r08_Row10_B8`** | Frozen Incumbent Anchor | **411** | **0.4567** | 0.7689 | **1.6304** | `0` | `0.0000` |
| `ref_C9` | Frozen Anchor | 406 | 0.4511 | **0.7711** | 1.6987 | `-5` | `+0.0683` |
| **`R09-D04__B8_overlay@seed-20261207`** | **Best R09 Overall (Uncalibrated)** | **406** | **0.4511** | 0.7578 | 1.6341 | `-5` (`[-19, +8]`) | `+0.0037` |
| `r08_Row06_B8` | Frozen Anchor | 405 | 0.4500 | 0.7578 | 1.6316 | `-6` | `+0.0012` |
| `R09-D03@seed-20261207__B8_overlay` | Track D (Uniform + NAP) | 405 | 0.4500 | 0.7600 | 1.6336 | `-6` (`[-20, +8]`) | `+0.0032` |
| `R09-D02@seed-20261208__B8_overlay` | Track D (Learned Raw, s2) | 404 | 0.4489 | 0.7700 | 1.6308 | `-7` (`[-22, +8]`) | `+0.0003` |
| `R09-D04_temp__B8_overlay@seed-20261208` | Track D (Temp Overlay, s2) | 404 | 0.4489 | 0.7600 | 1.7489 | `-7` (`[-24, +11]`) | `+0.1185` |
| **`R09-D04_temp__B8_overlay@seed-20261207`** | **Frozen Primary Endpoint (s1)** | **397** | **0.4411** | 0.7556 | 1.7470 | `-14` (`[-31, +2]`) | `+0.1166` |
| `ref_B8` | Frozen Anchor | 384 | 0.4267 | 0.7478 | 1.7975 | `-27` | `+0.1671` |
| `R09-C02@seed-20261207__B8_overlay` | Track C `C02` Overlay | 382 | 0.4244 | 0.7567 | 1.7388 | `-29` (`[-53, -5]`) | `+0.1084` |
| `R09-C05@seed-20261207__B8_overlay` | Astra `C05` Overlay | 382 | 0.4244 | 0.7578 | 1.7415 | `-29` (`[-54, -4]`) | `+0.1111` |
| `G_r09_3voter_temp__LOO_track_A` | Nested Panel (`C02` + Track D) | 375 | 0.4167 | 0.7422 | 1.6505 | `-36` | `+0.0201` |
| `G_r09_3voter_temp` | Nested 3-Track Panel (A+`C02`+D) | 374 | 0.4156 | 0.7456 | 1.7508 | `-37` | `+0.1204` |
| `R09-A06__B8_overlay@seed-20261208` | Astra `A06` Overlay (s2) | 373 | 0.4144 | 0.7411 | 1.8250 | `-38` | `+0.1946` |
| `ref_7g` | Frozen Anchor | 371 | 0.4122 | 0.7478 | 1.7618 | `-40` | `+0.1314` |
| `R09-C05@seed-20261208` | Best Track C Standalone | 287 | 0.3189 | 0.6922 | 1.8714 | `-124` | `+0.2410` |
| `R09-A04@seed-20261208` | Best Track A Standalone | 163 | 0.1811 | 0.4344 | 2.8719 | `-248` | `+1.2415` |
| `R09-B01..B03` | Track B (GPU 4 Pilot) | `PILOT_STOPPED` | — | — | — | `CAP_REFUSED` (`206.73s` / 36 targets on `cuda:4`) | — |

---

## 3. Four High-Confidence Scientific Conclusions (Jointly Verified by Sol & Astra)

1. **R08 Row 10's Lead Holds, Learned Gates Add Zero Interaction, and Standalone Temperature Calibration Over-Softened the 9th Voter**:
   - The pre-registered `2x2` difference-in-differences interaction between learned mixer gates and whole Soft-NAP was **`+1 hit` (`95% CI [-14, +16]`) on seed 1** and **`-1 hit` (`[-16, +15]`) on seed 2** (`D04 - D03` standalone `+1 / -1`). Relative to `r08_Row10_B8` (`411`), uncalibrated `R09-D04__B8_overlay` (`406`) rescued `26` rows and lost `31` (`+10` cross-family errors, `-5` within-family errors).
   - Independent log-odds inversion of the saved OOF probabilities proved that inner NLL calibration recovered inverse temperatures **`u = 1/T ∈ [0.353, 0.397]` (`0.3624–0.3926` on seed 1, i.e. `T ≈ 2.55–2.76 > 1`)**. In `softmax[(sum_{i=1}^8 log p_i + u * z_D04)/9]`, standalone softening **removed `61%–64%` of `D04`'s voting weight**, pulling the overlay back toward weaker `ref_B8` (`384`, `LL 1.7975`) and causing the reproducible **`+0.1129 / +0.1124` log-loss regression** (`406 -> 397` on seed 1).
2. **`R09-C02` Delivered Statistically Significant Orthogonal Panel Signal (`+17 Hits`, `-0.218 LL`), While `R09-C05` Improved Standalone LL Only**:
   - Inside `G_r09_3voter_temp` (`374/900`, `LL 1.750808`), **`R09-C02` was selected in all five folds** (`C05` stayed properly excluded from panel selection). Removing Track C (`G_r09_3voter_temp__LOO_track_C`: `357/900`, `LL 1.968940`) cost **`-17 hits` (`95% CI [1.975, 34.0]`) and `+0.218132 LL`**, and dropping noisy Track A (`G_r09_3voter_temp__LOO_track_A`, pure `C02 + Track D`) reached **`375/900` at `LL 1.650530`**.
   - Separately, Astra's jackknife-covariance **`R09-C05`** improved standalone log-loss over `R09-C01` by `~0.014` on both seeds (`282 vs 282`, `287 vs 285`) but missed its `+5`-hit covariance gate. On B8 overlays, `R09-C02@seed-20261207__B8_overlay` reached `382` (`LL 1.738768`, `+0.889 pp` 6-fam acc vs B8) and `R09-C05@seed-20261207__B8_overlay` reached `382` (`LL 1.741533`, `+1.000 pp` 6-fam acc vs B8; `18/50` on `gemini-3.8-flash` and `12/50` on `gpt-5.6-terra`, matching `B8` alone and improving over `Row10+B8`'s `13` and `10` only).
3. **Track A Order Signal Exists (`+23` Over Marginal, `+29` Over Permuted on Seed 2), But Missed Frozen Seed 1 and Falsified `R09-A06`**:
   - `R09-A02` beat marginal-only `R09-A01` by **`+23 / +23 hits`** (`-0.418 / -0.272 LL`) and hierarchical Markov `R09-A05` beat its permuted controls (`+13 / +7 hits`). Against block-permuted `R09-A03`, `R09-A02` passed on seed 2 (`+29 hits`, `CI [+7, +49]`, `5/5` folds) but **missed on frozen seed 1** (`+4 hits`, `CI [-14, +22]`, `2/5` nonnegative folds: `[-1, +6, -6, -2, +7]`).
   - Astra's `R09-A06` tail score was cleanly falsified: enabling the tail channel hurt standalone hits (`119 vs 122` seed 1, `134 vs 138` seed 2), worsened LL (`+0.0164 / +0.0174`), and lost `2` B8-overlay hits on each seed (`353 vs 355`, `373 vs 375`).
4. **Track B Stopped Fail-Closed at Its Runtime Cap (`206.73s` / 36 Targets on `cuda:4`)**:
   - The KV-cached 36-target pilot triggered `CAP_REFUSED / PILOT_STOPPED` cleanly against the 30-minute stage budget (linear `900/36` scaling reference `~86.1 min`), leaving Track B's 900-row accuracy untested while preventing wasted GPU hours.

---

## 4. Astra Post-Mortem: Ranked Non-Binding Proposals (ONLY If Controller Opens R10 — Do NOT Auto-Enter)

Per `GPT-6.2 Astra (high)` independent post-mortem (`ntl-r09-astra-postmortem-r09`), if and only if the controller authorizes **NTL-R10**, rank proposals in this exact order:

1. **#1 (Advance First) — Jointly-Fitted Nested Log-Pool of `r08_Row10_B8` + `R09-C02`**:
   - Form: `p(c | x) ∝ p_{Row10+B8}(c | x)^a * p_{C02}(c | x)^b`, with `a, b >= 0` fitted on genuine inner prompt folds with shrinkage toward `(1, 0)`.
   - Control & Falsification: Compare against both frozen `r08_Row10_B8` and a refitted `b = 0` control; reject complementarity if held-out LL fails to beat `b = 0`; require `>= 420 hits` and `dLL <= +0.02` for practical promotion (`>= 423 hits` and positive paired 95% BA CI lower bound for strong evidence).
2. **#2 — Single-Pass Causal Sequence Classifier Over Ordered Multi-Scale Windows**:
   - Form: `z = W * pool(h_1, ..., h_t)` over ordered windows of an approved cached backbone vs an identical encoder/head with within-passage window order shuffled before contextualization.
   - Falsification: Reject order mechanism unless it adds `>= +5 hits` on both seeds with `dLL <= +0.02`.
3. **#3 — Matched-Prompt Confusion Contrastive Training**:
   - Form: On admitted complete prompt groups, pair a same-author positive from another prompt with a confusable-author negative from the same prompt: `CE + lambda * max(0, m + d(anchor, pos) - d(anchor, neg))` (single-passage inference preserved).
   - Falsification: Against identical `lambda = 0`, require `>= +5` net corrections across `GLM/Claude`, `Gemini 3.8/3.7`, and `Terra/GPT` confusions with zero overall hit loss.

---

## 5. Provenance, Integrity & Audit Trail

- **Design Memo SHA-256**: `af10fd476488adf2b9f0b6fbf91be017776067946018565c81664eca06c6547b` (`R09_DESIGN_MEMO.md`)
- **Registry SHA-256**: `75015359adc9b526e74184cc8e45203c916f4e5a3e8c483e877c1c0b97c5fe8e` (`EXPERIMENT_REGISTRY.json`, 18 base configs)
- **Split SHA-256**: `2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00` (`r06_split_sha256`)
- **Final Run OOF Inventory SHA-256 (`run-002`)**: `093932579958e0614030f1d7194cbd031f6d234861261fe97b6f408960fe961f`
- **Remote Safety**: Zero files deleted remotely; zero foreign GPU/CPU processes touched; zero remaining R09 `tmux` sessions; zero Modal/cloud spend (`\$0.00`).
- **Independent Audit**: Completed by `GPT-6.2 Sol (high)` (`ntl-r09-sol-final-r09`, verbatim record & full closure log in `research/NTL-R09/SOL_REVIEW.md`); 1 HIGH redaction finding (`report.json` absolute path) and all 4 MEDIUM + 3 LOW polish items resolved prior to bundle sealing.
