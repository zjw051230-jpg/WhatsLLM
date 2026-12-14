# NTL-R09 Failure & Falsification Report

> **Scope**: `LOCAL_RESEARCH_ONLY` · **Submission Clearance**: `NOT_SUBMISSION_CLEARED` · **Holdout / `train.csv` / Lockbox**: `SEALED (0 accesses)` · **Cloud Spend**: `\$0.00`

This report documents every falsified hypothesis, negative result, runtime cap refusal, and production defect encountered during **NTL-R09** across all four research tracks (**A, B, C, D**) and the nested meta-panel (**`G_r09_3voter`**), backed exclusively by aggregate Dev-50 metrics (`900` rows, `50` prompts, frozen split `r06_split_sha256 = 2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`).

---

## 1. Executive Summary of Falsified Endpoints

- **Zero of 75 NTL-R09 predictors cleared the Practical Confirmation Gate (`>= 420 hits`, `>= +9 hits` over `r08_Row10_B8`, `dLL <= +0.02`) or Strong Evidence Gate (`>= 423 hits`, paired 95% BA CI lower bound `> 0`)**.
- **Incumbent `r08_Row10_B8` (`411/900`, `45.67% BA`, `1.630415 LL`) remained unbeaten across all 81 evaluated predictors (75 R09 predictors + 6 frozen anchors).**
- **Frozen Primary Contrast (`R09-D04_temp__B8_overlay@seed-20261207` vs `r08_Row10_B8`)**: **`397/900` (`44.11% BA`, `1.746975 LL`) vs `411/900` (`45.67% BA`, `1.630415 LL`)** -> **`-14 hits` (`95% CI [-31, +2]`, `frac_neg = 0.9395`, `dLL = +0.116560`)**.

---

## 2. Track-by-Track Scientific Failure Diagnosis

### 2.1 Track D (`R09-D01..D04`, 2x2 Convergence & Inner Temperature Calibration) — **FALSIFIED (`NEGATIVE`)**

| Predictor | Hits / 900 | BA-18 | 6-Fam Acc | Log Loss | `dHits` vs `Row10+B8` | `dLL` vs `Row10+B8` |
|---|---:|---:|---:|---:|---:|---:|
| `r08_Row10_B8` (anchor) | **411** | **0.4567** | 0.7689 | **1.6304** | `0` | `0.0000` |
| `ref_C9` (anchor) | 406 | 0.4511 | **0.7711** | 1.6987 | `-5` | `+0.0683` |
| `R09-D04__B8_overlay@seed-20261207` | 406 | 0.4511 | 0.7578 | 1.6341 | `-5` (`[-19, +8]`) | `+0.0037` |
| `R09-D03@seed-20261207__B8_overlay` | 405 | 0.4500 | 0.7600 | 1.6336 | `-6` (`[-20, +8]`) | `+0.0032` |
| `R09-D02@seed-20261208__B8_overlay` | 404 | 0.4489 | 0.7700 | 1.6308 | `-7` (`[-22, +8]`) | `+0.0003` |
| `R09-D04_temp__B8_overlay@seed-20261208` | 404 | 0.4489 | 0.7600 | 1.7489 | `-7` (`[-24, +11]`) | `+0.1185` |
| `R09-D04_temp__B8_overlay@seed-20261207` | 397 | 0.4411 | 0.7556 | 1.7470 | `-14` (`[-31, +2]`) | `+0.1166` |
| `R09-D02@seed-20261207__B8_overlay` | 395 | 0.4389 | 0.7489 | **1.6288** | `-16` (`[-33, +1]`) | **`-0.0016`** |

**Root Causes Identified (Verified by Independent OOF Log-Odds Inversion):**
1. **Zero Incremental `2x2` Interaction (`D04` vs Matched Controls)**: The pre-registered difference-in-differences interaction between learned mixer gates and whole Soft-NAP was **`+1 hit` (`95% CI [-14, +16]`) on seed `20261207`** and **`-1 hit` (`95% CI [-16, +15]`) on seed `20261208`** (and `D04 - D03` standalone was `+1 / -1 hit`). The large standalone Soft-NAP drop on seed 1 (`-21 hits` with learned gates, `-22 hits` with uniform gates) was a **seed-dependent simple effect** that flipped to `+2 / +3 hits` on seed 2, while overlaid onto `B8` raw `D04` reached `406` (`26` rescues vs `31` losses relative to `r08_Row10_B8`: `10` more cross-family errors and `5` fewer within-family errors). Learned mixer gates added no reproducible gain over uniform-gate `Row10+B8`.
2. **Inner-Loop 9th-Voter Temperature Calibration Over-Softened `D04`**: Fitting temperature `T` on standalone inner OOF NLL (`R09-D04_temp__B8_overlay`) degraded uncalibrated `R09-D04__B8_overlay` by **`-9 hits` (`95% CI [-24, +7]`) and `+0.1129 LL` (`95% CI [+0.0927, +0.1300]`)** on seed `20261207` (`+2 hits`, `+0.1124 LL` on seed `20261208`). Direct log-odds inversion of the saved OOF probabilities by both Astra and Sol recovered inverse temperatures **`u = 1/T ∈ [0.353, 0.397]` (`0.3624–0.3926` on seed 1, i.e. `T ≈ 2.55–2.76 > 1`)**. Because the overlay pool uses `softmax[(sum_{i=1}^8 log p_i + u * z_D04) / 9]`, standalone temperature softening **cut `D04`'s log-odds voting weight by `61%–64%`**, pulling the 9-voter overlay back toward weaker `ref_B8` (`384`, `LL 1.7975`).
3. **Directional Confusion Targets**: On `R09-D04__B8_overlay@seed-20261207`, `glm_to_claude` errors moved from `61` (`Row10+B8`) to `65`, while `gemini-3.8-flash` rose (`17` vs `13`, cutting `gemini38_to_gemini37` from `27` to `22`) and `gpt-5.6-terra` edged up (`11` vs `10`).

---

### 2.2 Track A (`R09-A01..A06`, Dual-Evaluator Trajectory Dynamics & Astra `A06` Tail Score) — **ORDER GATE MISSED SEED 1 / PASSED SEED 2; ABSOLUTE CAPACITY CEILING (`POINT_MISS`)**

| Predictor (Seed 1 / Seed 2) | Hits / 900 | BA-18 | Log Loss | Key Contrast |
|---|---:|---:|---:|---|
| `R09-A01` (marginal only) | `100` / `112` | `0.111` / `0.124` | `3.345` / `3.199` | Baseline marginal |
| `R09-A02` (sequential dynamics) | `123` / `135` | `0.137` / `0.150` | `2.927` / `2.927` | **`+23` / `+23 hits` vs `A01`** (`-0.418` / `-0.272 LL`) |
| `R09-A03` (permuted order control) | `119` / `106` | `0.132` / `0.118` | `3.001` / `2.996` | `A02 - A03`: **`+4` (`2/5` folds, MISS)** / **`+29` (`5/5` folds, `CI [+7,+49]`)** |
| `R09-A04` (conditional dynamics) | `117` / `163` | `0.130` / `0.181` | `2.895` / `2.872` | Best standalone Track A (`163` on seed 2) |
| `R09-A05` (hierarchical Markov) vs `A05_permuted` | `119` vs `106` (`s1`); `119` vs `112` (`s2`) | `0.132` vs `0.118` / `0.124` | `2.842` vs `2.850` / `2.849` | Deterministic ordered Markov (`+13` / `+7` over permuted) |
| `R09-A06` (Astra tail score) | `119` / `134` | `0.132` / `0.149` | `2.941` / `2.942` | Worse than `A06_tail_disabled` (`122` / `138`, `+0.0164 / +0.0174 LL`) |
| `R09-A06__B8_overlay` | `353` / `373` | `0.392` / `0.414` | `1.826` / `1.825` | `-2` hits vs `A06_tail_disabled__B8_overlay` (`355` / `375`); degraded `B8` (`384`) |

**Root Causes Identified:**
1. **Frozen Order Gate Missed on Seed 1**: `R09-A02` consistently beat marginal-only `R09-A01` (`+23 / +23 hits`, `-0.418 / -0.272 LL`), and deterministic hierarchical Markov scoring (`R09-A05`) beat its permuted controls (`+13 / +7 hits`). However, against block-permuted `R09-A03`, `R09-A02` cleared the order gate on seed `20261208` (`+29 hits`, `CI [+7, +49]`, `5/5` nonnegative folds) but **missed on frozen seed `20261207`** (`+4 hits`, `CI [-14, +22]`, only `2/5` nonnegative folds: `[-1, +6, -6, -2, +7]`).
2. **Severe Capacity Ceiling at 1.7B 4-Scalar Proxy Bandwidth**: Pure 1D scalar token-probability trajectories from `qwen3-1.7b-base` + `smollm2-1.7b` plateaued at `100–163/900` (`11.1%–18.1% BA`), ~220–250 hits weaker than embedding classifiers. Blending such low-SNR logits at fixed `1/9` weight degraded `ref_B8` (`384 -> 353/373`) and hurt `G_r09_3voter` (`+0.1003 LL` vs `LOO_track_A`).
3. **Astra `R09-A06` Tail-Score Hypothesis Cleanly Falsified**: Enabling the temperature-orthogonal tail channel hurt standalone hits (`119 vs 122` seed 1, `134 vs 138` seed 2), worsened standalone LL (`+0.0164 / +0.0174`), and cost `-2` B8-overlay hits on both seeds (`353 vs 355`, `373 vs 375`), missing its `+5`-hit gate. Local temperature orthogonality under a `1.7B` proxy LM does not isolate the generator's true decoding tail.

---

### 2.3 Track B (`R09-B01..B03`, Fold-Safe Reference-Conditioned Likelihood) — **STOPPED BY RUNTIME CAP (`PILOT_STOPPED / CAP_REFUSED`)**

- Executed cleanly on idle physical **GPU 4** (`cuda:4`, process-local `cuda:0`, `448 MiB / 0%` at launch) in `run-002` (`12:51:48–12:55:15 CST`) with exact KV prefix caching (`qwen3-1.7b-base`) and real `ModernBERT L100` embedding lookup (`B03`).
- The 36-target × 18-class pilot elapsed **`206.73s` (`3.45 min`)** (for scale reference, linear `900/36` scaling gives `~86.1 min` vs the frozen `30.0-minute` stage budget; the actual gate in `track_b_condlik.py:1738–1777` checks p95 and reserve-adjusted forecasts including reference-bank selection, and `stage_manifest.json` persisted `pilot_status = CAP_REFUSED` and elapsed time without per-component timing breakdown).
- Per the pre-registered fail-closed rule, `track_b` skipped full CV (`PILOT_GATE_NOT_PASSED`, `0.0002s`), released GPU 4 (`35s` prior to another user's job), and handed off cleanly to `G_r09_3voter`. Because Track B stopped at its pilot runtime cap, its 900-row attribution accuracy remains untested.

---

### 2.4 Track C (`R09-C01..C05`, Hierarchical Random-Effects Style Distributions & Astra `C05`) — **WEAK STANDALONE (`287`), SIGNIFICANT `C02` COMPLEMENTARITY IN `G_r09` (`+17 HITS, -0.218 LL`)**

- Standalone generative densities topped out at **`287/900` (`31.89% BA`, `1.8714 LL`)** with Astra **`R09-C05@seed-20261208`**, vs shared-covariance `R09-C01` (`282 vs 282` seed 1, `287 vs 285` seed 2; `C05` improved standalone LL by `~0.014` on both seeds, missing its `+5`-hit covariance gate).
- Neither prompt-random-effect pairing (`C02` vs `C01`: `-7 / -6 hits`) nor Student-t 2-component mixtures (`C04` vs `C04_1comp`: `+8 / +1 hits`, CI straddling zero) cleared standalone generative mechanism gates.
- **Exact Overlay Separation**:
  - **`R09-C02@seed-20261207__B8_overlay`**: `382/900` (`LL 1.738768`, **`-0.0587 LL` vs `ref_B8`**, `+0.889 pp` 6-family accuracy over `ref_B8`).
  - **`R09-C05@seed-20261207__B8_overlay`**: `382/900` (`LL 1.741533`, **`-0.0560 LL` vs `ref_B8`**, `+1.000 pp` 6-family accuracy over `ref_B8`). On target classes, `C05+B8` scored `18/50` (`gemini-3.8-flash`) and `12/50` (`gpt-5.6-terra`) vs `r08_Row10_B8`'s `13` and `10` — note `ref_B8` alone already scored `18` and `12`, so this is an advantage over `Row10+B8` only, not over `B8`.
- **Statistically Significant Panel Contribution from `R09-C02`**: Inside `G_r09_3voter_temp` (`374/900`, `LL 1.750808`), **`R09-C02` was selected in all five outer folds** (`C05` was properly excluded from panel selection). Removing Track C (`G_r09_3voter_temp__LOO_track_C`: `357/900`, `LL 1.968940`) cost **`-17 hits` (`95% CI [1.975, 34.0]`) and `+0.218132 LL`**, proving that generative Mahalanobis/density class-odds add genuine orthogonal signal conditional on Tracks A+D.

---

### 2.5 `G_r09_3voter` (Nested Multi-Track Panel) — **BEATS BEST SINGLE BY `+17 HITS`, TRAILS `Row10+B8` (`374` vs `411`)**

- `G_r09_3voter_temp` (`374/900`, `LL 1.750808`) beat `G_r09_3voter_best_single` (`357/900`, `LL 1.815250`) by `+17 hits` (`CI [-3, +39]`) and `-0.064442 LL`.
- Removing Track A (`G_r09_3voter_temp__LOO_track_A`, pure `C02 + Track D`) improved to **`375/900` and `LL 1.650530` (`-0.1003 LL` better)**, confirming that equal-weight pooling of noisy 1.7B Track A logits degraded the cleaner Track C + D combination.

---

## 3. Engineering & Operational Defects Caught and Resolved

1. **Pre-Run Independent Audits (`Sol` v1–v4)**: Caught and resolved **17 real defects** prior to remote compute (`0 HIGH` blockers at launch, `96/96` local tests + `15/15` remote real-cache tests PASS).
2. **Mid-Run Defect (`run-000` Track A)**: Fixed `run.py:1004–1012` `AttributeError: 'dict' object has no attribute 'nodes'` via `Order 10` (`_dag_parts` helper + `R09-A06__B8_overlay` publication + `97/97` local tests + `Sol` `PASS`), preserving all `101 min` of already-completed remote stages (`replay`, `track_c`, `track_d`, `track_a_extract`) via `--skip-completed` across `run-001` and `run-002`.
3. **Final Audit Redaction Fix (`Order 11`)**: `Sol` final audit caught an exposed remote username inside the absolute `resource_ledger_path` field of `report.json:5486`. Fixed `evaluate.py` to emit strictly project-relative POSIX paths (`runs/NTL-R09/resource_ledger.json`), sanitized all persisted `report.json` copies, and enforced absolute home-directory path rejection in the ZIP release byte scanner.
4. **OAI Account-Switch Notice**: One exhaustion-gated switch (`oai_acct_2` `5h == 0%` -> `oai_acct_1` `100% 5h / 67% weekly`) occurred cleanly at `2026-12-12 08:43:54 CST` with zero cross-account thread resumes. Per temporary R09 user directive, the first `GPT-6 Luna Max` task dispatched on `oai_acct_1` (`ntl-r09-oai-switch-continue-01`) attempted to send `"继续"` to the two specified conversations and returned `BLOCKED` because Codex's `workspace-write` sandbox blocks ChatGPT/Antigravity/Safari GUI access.
