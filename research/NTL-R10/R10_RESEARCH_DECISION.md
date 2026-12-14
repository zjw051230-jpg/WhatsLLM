# NTL-R10 Research Decision Report

- **Experiment**: `NTL-R10` — Fine-Grained Attribution Architectures, Grouped Experts, Pairwise Probability Coupling, Nested Fusion Calibration & Source-Aware Domain Adaptation
- **Run ID**: `run-003` (remote CPU-only 16-thread execution, `2026-12-12T21:04:08+08:00` to `2026-12-12T21:37:52+08:00`, wall time `33m 44s`, exit code `0`)
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`
- **Cloud Spend**: `$0.00` (zero GPU touch, zero Modal resources, zero remote deletions, zero Holdout / `train.csv` / Lockbox access)
- **Frozen Split Contract**: Dev-50 (`50 prompts × 18 classes = 900 rows`, 5-fold GroupKFold, `r06_split_sha256 = 2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`, `50 rows/class`, `BA_18 = hits / 900`, FP64 multi-class log loss with `1e-12` floor)
- **Protocol Status**: **COMPLETE — HARD STOP** (No automatic entry into R11 or R12)

---

## 1. Executive Gate Verdict

| Pre-Registered Gate / Criterion | Requirement | Observed Outcome (`run-003`) | Status |
|---|---|---|---|
| **Primary Endpoint (`R10-H02_cond`)** | Fixed `alpha = 0.5` two-seed average-before-blend conditional over `r08_Row10_B8 (411)` | **`384 / 900` (`42.67% BA`), `LL = 1.690673`** (`-27 hits`, `95% CI [-45, -9]`; `+0.060258 LL`, `CI [+0.008964, +0.114522]`) | **FAIL (Falsified)** |
| **Practical Promotion Gate** | `>= 420 hits` (`+9` vs `411`) & `ΔLL <= +0.02` & fold/seed consistency | **0 / 51 ranked candidates** met `>= 420` (best R10 candidate on hits: `R10-F01 = 407`, `-4` vs `411`) | **FAIL** |
| **Strong Evidence Gate** | `>= 423 hits` (`47.0% BA`) & paired 95% BA CI lower bound `> 0` vs `411` & mechanism + 2nd-seed pass | **0 / 51 candidates** passed | **FAIL** |
| **Track P Mechanism Gate (`R10-P02`)** | `>= +5 hits` vs `P01`, `>= H02_cond` hits, `LL <= H02_cond + 0.02`, nonconstant reliability, strict LL win vs all controls | **`399 / 900` (`44.33% BA`), `LL = 1.612922`** (`+10` vs `P01`, `+15` vs `H02_cond`, `-0.017493 LL` vs `r08_Row10_B8`) | **PASS (5/5 checks)** |
| **Track F Nested Complementarity (`R10-F03`)** | Strictly beat both fixed `(A=1, B=0)` and refit `(B=0)` on pooled outer NLL under verified true-nested DAG | **`379 / 900`, `LL = 1.657635`** (`+5 hits`, `-0.485652 LL` vs fixed; `+5 hits`, `-0.068621 LL` vs refit `B=0`, `5/5` folds) | **PASS (`R10_F_PROVENANCE_VERIFIED`)** |
| **Optional GPU DeBERTa Pilot Gate** | Trigger ONLY if `H01` or `H02` shows empirical signal over incumbent `411` | Not triggered (`H01_cond = 387`, `H02_cond = 384`, both strictly below `411`) | **NOT TRIGGERED (Correctly gated)** |

### Retention & Disposition Summary
- **Retained Incumbents (Unchanged)**:
  - **Primary BA Incumbent**: `r08_Row10_B8` — **`411 / 900` (`45.67% BA`), `LL = 1.630415`**
  - **Complementary Retained Incumbent**: `ref_C9` — **`406 / 900` (`45.11% BA`), `LL = 1.698715`**
- **Retained Non-Promoted Research Benchmarks**:
  - **`R10-F02`** (`403 / 900`, **`LL = 1.598731`**, `93.78%` sum-prob 3-group accuracy) — **lowest verified multi-class log-loss across the entire R06–R10 history** (`-0.031684 LL`, `CI [-0.04276, -0.02050]` vs `r08_Row10_B8`).
  - **`R10-P02`** (`399 / 900`, **`LL = 1.612922`**) — **strongest validated algorithmic mechanism of R10** (`5/5` combined mechanism checks passed, `58.1%` triangle cycle RMS reduction, strictly beats `r08_Row10_B8` on log-loss by `-0.017493`, `CI [-0.024123, -0.010892]`).
  - **`R10-F03`** (`379 / 900`, `LL = 1.657635`) — **verified true-nested calibration framework** (`45` carrier fits, `60` directed inner slices, `10` calibration fits, `0` fold leakage).
- **Eliminated from Frozen-Carrier Pursuit**:
  - `R10-H02_cond` & `R10-H_joint_cond` (falsified against all four matched controls including random partition `R10-H04_cond`).
  - `R10-P03` (Top-3 hard rerank degrades LL and loses uncovered recoveries vs full-graph `P01`/`P02`).
  - `R10-S01` (linear Daumé shared+private source splitting overfits and loses strictly to pooled `S00` and sham-source `S00_cap` on LL).

---

## 2. Master Benchmark Table (18-Class BA vs 6-Vendor Family vs 3-Confusion-Group)

> **Metric Discipline**: 3-group accuracy (`~91–94%`) and 6-vendor accuracy (`~71–77%`) are reported **strictly separately** from 18-class balanced accuracy (`hits / 900`). Group accuracy is never conflated with fine-grained 18-class attribution performance.

| Model | Seed | Hits / 900 | `BA_18` | `LL` (FP64) | 6-Vendor Acc | 3-Group Mapped | 3-Group Sum-Prob | Within / Cross Group Err | `ΔHits` vs `411` | `ΔLL` vs `411` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`r08_Row10_B8` (Incumbent)** | `20261207` | **411** | **45.67%** | 1.630415 | 76.89% | 92.89% | 93.22% | 425 / 64 | `0` | `0.000000` |
| **`ref_C9` (Retained Anchor)** | `20261207` | 406 | 45.11% | 1.698715 | **77.11%** | 92.56% | 93.00% | 427 / 67 | `-5` | `+0.068300` |
| `r08_Row06_B8` | `20261207` | 405 | 45.00% | 1.631592 | 75.78% | 92.44% | 93.33% | 427 / 68 | `-6` | `+0.001177` |
| `ref_B8` | `20261207` | 384 | 42.67% | 1.797506 | 74.78% | 92.44% | 92.67% | 448 / 68 | `-27` | `+0.167091` |
| `ref_7g` | `20261207` | 371 | 41.22% | 1.761810 | 74.78% | 92.22% | 92.56% | 459 / 70 | `-40` | `+0.131395` |
| **`R10-F01` (9-vote shared pool)** | `20261207` | **407** | **45.22%** | 1.655515 | 76.56% | 92.44% | 93.11% | 425 / 68 | `-4` | `+0.025100` |
| **`R10-F02` (10-voter equal pool)** | `20261207` | 403 | 44.78% | **1.598731** | 76.33% | 92.67% | **93.78%** | 431 / 66 | `-8` | **`-0.031684`** |
| **`R10-F03` (True-nested 3-voter)** | `20261207` | 379 | 42.11% | 1.657635 | 74.33% | 92.00% | 93.00% | 449 / 72 | `-32` | `+0.027220` |
| `R10-F03_B0` (Nested refit `B=0`) | `20261207` | 374 | 41.56% | 1.726256 | 73.22% | 90.44% | 92.22% | 440 / 86 | `-37` | `+0.095841` |
| `R10-F03_fixed` (Fixed `A=1,B=0`) | `20261207` | 374 | 41.56% | 2.143288 | 73.22% | 90.44% | 91.67% | 440 / 86 | `-37` | `+0.512873` |
| **`R10-H02_cond` (Primary)** | `20261207` | 384 | 42.67% | 1.690673 | 75.22% | 91.67% | 93.22% | 441 / 75 | **`-27`** | **`+0.060258`** |
| `R10-H02_cond_seed_child` (s1 / s2) | `07 / 08` | 379 / 384 | 42.11 / 42.67% | 1.7386 / 1.7280 | 75.33 / 76.11% | 92.22 / 92.33% | 93.22 / 93.22% | 451/70 · 447/69 | `-32 / -27` | `+0.108 / +0.098` |
| `R10-H00_cond` (Flat MLP control) | `20261207` | 387 | 43.00% | 1.685876 | 74.00% | 91.56% | 93.22% | 437 / 76 | `-24` | `+0.055461` |
| `R10-H00_linear_cond` (Linear) | `20261207` | 388 | 43.11% | 1.646561 | 76.22% | 92.00% | 93.22% | 440 / 72 | `-23` | `+0.016146` |
| `R10-H01_cond` (3-group linear) | `20261207` | 387 | 43.00% | 1.655195 | 76.33% | 91.89% | 93.22% | 440 / 73 | `-24` | `+0.024780` |
| `R10-H03_cond` (6-vendor control) | `20261207` | 398 | 44.22% | 1.669253 | 76.00% | 92.33% | 93.22% | 433 / 69 | `-13` | `+0.038838` |
| **`R10-H04_cond` (Random 7/4/7)** | `20261207` | **402** | **44.67%** | **1.613371** | 76.00% | 92.44% | **93.78%** | 430 / 68 | `-9` | **`-0.017044`** |
| `R10-H_joint_cond` (Shared trunk) | `20261207` | 380 | 42.22% | 1.705374 | 74.56% | 91.44% | 93.22% | 443 / 77 | `-31` | `+0.074959` |
| **`R10-P02` (Astra Shared+Resid)** | `20261207` | **399** | **44.33%** | **1.612922** | 75.44% | 92.89% | 93.22% | 437 / 64 | `-12` | **`-0.017493`** |
| `R10-P02_mean` (Group-mean `R`) | `20261207` | 397 | 44.11% | 1.615955 | 75.78% | 92.56% | 93.22% | 436 / 67 | `-14` | `-0.014460` |
| `R10-P02_uniform` (Uniform `R`) | `20261207` | 390 | 43.33% | 1.625892 | 76.56% | 92.22% | 93.22% | 440 / 70 | `-21` | `-0.004523` |
| `R10-P01` (48-edge independent) | `20261207` | 389 | 43.22% | 1.630629 | 76.67% | 91.89% | 93.22% | 438 / 73 | `-22` | `+0.000214` |
| `R10-P03` (Top-3 rerank) | `20261207` | 388 | 43.11% | 1.647278 | 76.89% | **93.11%** | 93.22% | 450 / 62 | `-23` | `+0.016863` |
| `R10-P04` (Gated coupling) | `20261207` | 389 | 43.22% | 1.627076 | 76.22% | 91.89% | 93.22% | 438 / 73 | `-22` | `-0.003339` |
| `R10-S00` (Pooled D2 = `H00_lin`) | `07 / 08` | 355 / 356 | 39.44 / 39.56% | 1.9071 / 1.8885 | 73.00 / 73.56% | 87.67 / 87.78% | 90.00 / 90.56% | 434/111 · 434/110 | `-56 / -55` | `+0.277 / +0.258` |
| `R10-S00_cap` (Sham-source ctrl) | `07 / 08` | 353 / 354 | 39.22 / 39.33% | 1.9164 / 1.9149 | 72.89 / 73.33% | 88.22 / 88.00% | 90.33 / 90.56% | 441/106 · 438/108 | `-58 / -57` | `+0.286 / +0.285` |
| `R10-S01` (Daumé shared+private) | `07 / 08` | 347 / 359 | 38.56 / 39.89% | 1.9760 / 1.9708 | 72.56 / 73.78% | 88.89 / 89.22% | 90.44 / 90.56% | 453/100 · 444/97 | `-64 / -52` | `+0.346 / +0.340` |
| `R10-S02` (Official-only head) | `07 / 08` | 290 / 300 | 32.22 / 33.33% | 2.4584 / 2.4245 | 65.67 / 66.33% | 83.56 / 84.11% | 86.44 / 87.11% | 462/148 · 457/143 | `-121 / -111` | `+0.828 / +0.794` |
| `R10-S02_full` (Official pipeline) | `07 / 08` | 333 / 318 | 37.00 / 35.33% | 2.3124 / 2.3180 | 69.00 / 70.00% | 84.00 / 84.56% | 86.33 / 88.00% | 423/144 · 443/139 | `-78 / -93` | `+0.682 / +0.688` |
| `R10-S03` (S01 Q1 `p^0.9` soften) | `07 / 08` | 347 / 359 | 38.56 / 39.89% | 1.9543 / 1.9493 | 72.56 / 73.78% | 88.89 / 89.22% | 90.56 / 90.56% | 453/100 · 444/97 | `-64 / -52` | `+0.324 / +0.319` |

---

## 3. Track-by-Track Scientific Findings

### 3.1 Track H — Semantic Group-Expert Routing Falsified (`R10-H02_cond = 384`, `-27` vs `411`)

1. **Decisive Falsification Against All Four Matched Controls**:
   - Under matched total capacity (`15,453` trainable parameters/seed for `H00`, `H02`, `H04`; note `H02_cond` bypasses its `891`-parameter router so active conditional parameters = `14,562`), **`R10-H02_cond` (`384`, `LL 1.6907`) lost to every single matched control**:
     - vs `R10-H00_cond` (flat MLP): `-3 hits` (`CI [-21.025, +16]`), `+0.004797 LL`
     - vs `R10-H00_linear_cond` (flat linear): `-4 hits`, `+0.044112 LL`
     - vs `R10-H01_cond` (3-group linear): `-3 hits`, `+0.035478 LL`
     - vs `R10-H03_cond` (6-vendor): `-14 hits` (`CI [-31, +4]`), `+0.021419 LL`
     - vs **`R10-H04_cond` (random 7/4/7 partition)**: **`-18 hits` (`CI [-43, +7]`)**, **`+0.077301 LL` (`CI [+0.037744, +0.117536]` — strictly worse LL!)**
   - Shared-trunk joint supervision (`R10-H_joint_cond = 380 / LL 1.7054`) degraded even further (`-31 hits` vs `411`).

2. **Two-Part Mechanistic Diagnosis**:
   - **Representation Ceiling on the Frozen 296-D Carrier**: All standalone heads trained on the 4-backbone frozen Soft-NAP + 296-D PCA carrier plateaued at `338–367 hits` (`H00 MLP 340/346`, `H00 linear 355/356`, `H01 360/364`, `H02 338/358`, `H03 361/351`, `H04 319/302`), far below the multi-view incumbent `r08_Row10_B8` (`411`). `H02` standalone mean (`361 hits`, `LL 1.9987`) had mean max probability `58.44%` vs `40.11%` accuracy — severe overconfidence.
   - **Hard Semantic Partitioning Amplifies Destructive Sibling Log-Odds Overrides**: Under fixed `alpha = 0.5` conditional geometric pooling ($\log(p'_i/p'_j) = \tfrac{1}{2}\log(p_{0i}/p_{0j}) + \tfrac{1}{2}\log(s_i/s_j)$), `H02` placed the incumbent's top-2 candidates into the same expert head on `791 / 900` rows (vs `582` for `H03` and only `194` for `H04`), reversing `179` incumbent top-2 orderings (`mean L1 displacement = 0.4643`, `58 rescues / 85 losses`, net `-27`) compared to `H04`'s `47` reversals (`mean L1 displacement = 0.3076`, `40 rescues / 49 losses`, net `-9`). Exact LL decomposition ($\text{LL} = \mathbb{E}[-\log r_G] + \mathbb{E}[-\log s_{Y|G}]$) confirms `H04_cond` improved both semantic group LL (`0.2636 -> 0.2319`, `-0.0317`) and within-group conditional LL (`1.4271 -> 1.3815`, `-0.0456`). Thus `H04`'s advantage is not a general random-partition theorem (it used one seeded partition and scored only `311` standalone), but direct evidence that **unattenuated fixed-`alpha` semantic head replacement damages well-calibrated incumbent sibling decisions**.
   - **Router Isolation**: `H02`'s direct mean router reached `831 / 900` (`92.33%`), while `H02_cond` bypassed the router and inherited `p0`'s `839 / 900` (`93.22%`) sum-prob group accuracy. Even under true-group oracle conditioning, `H02_cond` lost `27` oracle hits vs `p0` (`411` vs `438` oracle-group hits), proving the deficit is purely intra-group discrimination and calibration, not routing.

### 3.2 Track P — `R10-P02` Passes All 5/5 Mechanism Checks & Beats Incumbent on Log-Loss

1. **Mathematical Mechanism Validated (`R10-P02 = 399 / LL 1.612922`)**:
   - `R10-P02` combines (i) shared class directions with strongly regularized pair-specific residuals $f_{ij}(z) = (w_i - w_j + v_{ij})^\top z + b_{ij}$ and (ii) inner excluded-prompt Kish/SE uncertainty weights $R_e = \frac{N_e}{N_e+40}\operatorname{clip}\!\big(1 - (M_e + \text{SE}_e)/\log 2, 0, 1\big)$ inside an anchored Laplacian coupling solver $(B^\top W B + I)b^* = B^\top W d + \ell_0$.
   - **Sequential Mechanism Ablation**:
     - `P01` (48 independent edges, `389 / 1.630629`) $\to$ `P02_uniform` (shared+residual, uniform $W$: `390 / 1.625892`, `+1 hit`, `-0.004736 LL`) $\to$ `P02_mean` (group-mean attenuation: `397 / 1.615955`, `+7 hits`, `-0.009937 LL`) $\to$ **`P02`** (edge-specific uncertainty placement: **`399 / 1.612922`**, `+2 hits`, **`-0.003034 LL`, `CI [-0.005306, -0.000909]`**).
     - Across all 74 within-group triangles, unweighted cycle RMS dropped **58.1%** (`1.058606 -> 0.443034`).
     - Reliability weights were strongly nonconstant across all 3 groups (`G0 mean R = 0.1882`, `G1 = 0.0597`, `G2 = 0.1326`; `49 / 240` edge-fold observations cleanly received `R = 0`, including near-indistinguishable pairs `GLM–GLM Flash`, `Gemini 3.7–3.8`, and `Luna–Terra`, whereas clean pairs like `Opus 5–Sonnet` received `R = 0.498`).
     - **`P02` vs `r08_Row10_B8`**: `-12 hits` (`CI [-25, 0]`, all 12 within-group, `71` switched decisions = `11 rescues / 23 losses`, `mean L1 displacement = 0.0771` vs `P01`'s `0.2574`), while **strictly beating the frozen incumbent on log-loss (`1.612922` vs `1.630415`, `ΔLL = -0.017493`, `CI [-0.024123, -0.010892]`)**!
2. **Why `P02` Still Trails `411` on Hits & Why `P03` Failed**:
   - Uncertainty attenuation prevents catastrophic overrides (cutting `P01`'s `223` switches down to `71`), but **shrinkage alone cannot manufacture missing fine-grained authorship features** on the 296-D frozen carrier (`-0.018593 LL` comes from `829` unchanged-argmax rows, while the `71` switched rows contribute `+0.001100 LL` and `-12 hits`).
   - `R10-P03` (Top-3 hard rerank on `P01`) had `77.0%` (`693 / 900`) top-3 coverage, `0` out-of-set fallbacks, and finished at `388 / 1.647278` (`-1 hit`, `+0.016650 LL`, `CI [+0.00510, +0.02806]` vs `P01`): pruning to top-3 sacrificed `3` true recoveries outside top-3 while worsening LL on covered rows (`1.3116 -> 1.3360`).

### 3.3 Track F — Lowest R06–R10 Log-Loss (`R10-F02`) & Verified True-Nested Calibration (`R10-F03`)

- **`R10-F01` (`407 / 1.655515`)**: Normalized geometric mean of `ref_C9` and `r08_Row10_B8` (verified to `2.22e-16`); beats `ref_C9` by `+1 hit` / `-0.043200 LL`, trails `r08_Row10_B8` by `-4 hits` (`27` rescues / `31` losses) / `+0.025100 LL`.
- **`R10-F02` (`403 / 1.598731`)**: Equal `1/10` log-pool across all 10 unique voters. Achieves the **lowest verified multi-class log-loss across R06–R10** (`-0.031684 LL`, `CI [-0.04276, -0.02050]` vs `r08_Row10_B8`; `-0.099984 LL` vs `ref_C9`), improving both group LL (`0.2636 -> 0.2522`) and conditional LL (`1.3668 -> 1.3465`) and every length quartile (`Q1..Q4`), with `93.78%` sum-prob 3-group accuracy. Its `-8 hits` (`CI [-27, +10]`, `38 rescues / 46 losses` over `159` switches) illustrates the BA-vs-LL dissociation and keeps it as a probability-quality benchmark rather than a BA promotion.
- **`R10-F03` (`379 / 1.657635`, `R10_F_PROVENANCE_VERIFIED`)**: Rebuilt 3 fresh voters (`fresh_R08_Row10_standalone`, `fresh_R09-C02`, `fresh_R10-H02_standalone`) across `45` carrier fits, `30` double-excluded pair fits (`60` directed inner slices, `720` inner rows/outer fold), `10` calibration fits, and `15` outer fits with zero leakage. Learned `A = 0.500` (at lower bound in all 5 folds) and interior `B = 0.169–0.189` (mean `0.179`), beating both `F03_fixed` (`374 / 2.1433`, `-0.485652 LL`) and `F03_B0` (`374 / 1.7263`, `+5 hits`, `-0.068621 LL`, `CI [-0.088283, -0.045930]`) in **all 5/5 folds**. Validated only for this 3-voter fresh panel (historical B8 lacks double-excluded inner lineage).

### 3.4 Track S — Strong Positive D2 Transfer, Negative Daumé Splitting, Q1 Softening

- **D2 External Data Value Is Large & Unambiguous**: Holding the carrier fixed, `R10-S00` (`355/356`, bitwise identical to `R10-H00_linear`, `max_abs_diff = 0.0`) beats official-only `R10-S02` (`290/300`) by **`+65 / +56 hits`** and **`-0.551 / -0.536 LL`**. Even removing external data from the entire preprocessing pipeline (`R10-S02_full = 333/318`, `LL 2.312/2.318`), D2 adds **`+22 / +38 hits`** and **`-0.405 / -0.429 LL`**.
- **Daumé Shared+Private Source Splitting (`R10-S01`) Failed**: `R10-S01` (`347/359`, `LL 1.976/1.971`, `16,038` params) lost to both pooled `R10-S00` (`+0.0689 / +0.0823 LL`) and the true sham-source capacity control `R10-S00_cap` (`353/354`, `LL 1.916/1.915`, `ΔLL = +0.0596 / +0.0558`, both CIs strictly positive). `S01` inflated mean max confidence to `~58.1%` vs `38.6–39.9%` BA, degrading conditional LL.
- **Length Regime & `R10-S03` Clarification**: Across fold-local Unicode code-point quartiles (`Q1..Q4`: `230 / 222 / 221 / 227` rows), `r08_Row10_B8` rises monotonically from `38.26%` (`88/230`, `LL 1.843`) in Q1 to `55.07%` (`125/227`, `LL 1.407`) in Q4. `R10-S03` applies deterministic temperature softening $p' \propto p^{0.9}$ on Q1 of `S01`: by monotonicity it preserves all `1,800` argmax decisions (`0` hit delta, `2,000/2,000` bootstrap ties) while cutting Q1 LL (`2.351 -> 2.266`) and overall LL (`-0.0216 / -0.0215`, `CI` strictly negative).

---

## 4. Non-Binding Ranked Guidance for Future R11 / R12 (NO AUTO-ENTRY)

> **HARD STOP**: Nothing in this section authorizes launching R11 or R12. All proposals below require explicit user approval before execution.

1. **Priority 1 (R11) — End-to-End Representation Specialization (Breaking the Frozen-Carrier Ceiling)**:
   - Train matched frozen (uncompressed + compressed controls) vs LoRA / end-to-end fine-tuned authorized non-Chinese backbone(s) under identical D2 `2:1` source masses, prompt-exclusive 5-fold splits, and independent single-passage inference, testing `CE` vs `CE + λ * sibling-contrastive` loss.
   - *Proposed Go/No-Go*: `>= +10` standalone hits over matched uncompressed frozen control + improved true-group conditional LL + consistent direction across 2 seeds before testing an anchor overlay against `411`.
2. **Priority 2 (R11) — Port `R10-P02` onto Specialized Representations**:
   - Transfer the validated `R10-P02` shared+residual + excluded-prompt Kish/SE uncertainty-weighted Laplacian coupling directly onto R11's richer fine-tuned features (2×4 factorial crossing carrier quality × `{P01, P02_uniform, P02_mean, P02}`).
   - *Proposed Go/No-Go*: Reproduce all 5/5 `P02` mechanism checks, beat `399 hits / 1.612922 LL`, and achieve net positive switches (`rescues > losses`) vs `r08_Row10_B8` across both seeds.
3. **Priority 3 (R11) — Stronger Genuinely Nested Calibration Panel**:
   - Combine R11's specialized discriminative voters with complementary generative evidence (`R09-C02`) under `R10-F03`'s verified double-excluded nested protocol, expanding `A`'s pre-registered lower bound below `0.5` so temperature calibration is interior.
   - *Proposed Go/No-Go*: Beat nested `B=0` refit in `>= 4/5` folds with paired LL CI strictly `< 0`; treat beating `R10-F02`'s `1.598731` as the secondary probability-quality benchmark.
4. **Priority 4 (R12) — True Conditional Generator Likelihood (Conditional on Weight Access & Inference Contract)**:
   - Evaluate direct generator log-likelihood $\ell_m = \sum_t \log p_{\theta_m}(x_t \mid u, x_{<t})$ with byte/char normalization ONLY for authorized open-weight generators AND ONLY if prompt-conditioning is legal under the inference contract (otherwise marginal/passage-only proxies must be validated separately; never use proxy perplexity as generator likelihood).

---

## 5. Verification & Provenance Attestation
- Independent read-only `GPT-6.2 Sol (high)` audit verified all `560` metric values across all `70` predictor-seed OOFs (`350` Parquet files) with **`0.0` max FP64 discrepancy**, all `178` nodes of `track_f_nested_dag.json` (`0` fold overlaps), bitwise `S00 == H00_linear` parity, and closure of all `HIGH`/`MEDIUM` findings (see `SOL_REVIEW.md`).
- Scientific post-mortem independently cross-checked by `GPT-6.3 Astra (high)` (`ntl-r10-astra-postmortem-r10`).
- All outputs remain `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`. Holdout, `train.csv`, and Lockbox remain sealed.
