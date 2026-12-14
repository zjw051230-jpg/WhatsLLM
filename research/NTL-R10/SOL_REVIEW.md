# Independent Read-Only Audit & Sign-Off (`SOL_REVIEW.md`)

- **Experiment**: `NTL-R10` (`run-003`)
- **Auditor**: `GPT-6.2 Sol` (`effort=high`, `sandbox=read-only`, fresh independent thread `01a26a7e-9bbe-7fa1-a0fe-eefe13d848e4`)
- **Pre-Run Audit Trail**: `ntl-r10-sol-design-review-v1` (`APPROVED_FOR_IMPLEMENTATION`, `0 HIGH`) → `ntl-r10-sol-prerun-v1..v5` (`APPROVED_FOR_REMOTE_SMOKE_AND_RUN`, `0 HIGH`, all 14 findings closed)
- **Final Audit Trail**:
  - `ntl-r10-sol-final-r10` (v1): Raw-OOF independent recalculation (`0 HIGH`, `2 MEDIUM`, `2 LOW`)
  - `ntl-r10-sol-final-r10-v2` (v2): Post-Fix 12 verification (`0 HIGH`, `1 MEDIUM`, `2 LOW`)
  - `ntl-r10-sol-final-r10-v3` (v3): Post-Fix 13 final sign-off — **`PASS (0 HIGH, 0 MEDIUM, 0 LOW)`**
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`

---

## 1. Final Verdict

**`PASS — 0 HIGH · 0 MEDIUM · 0 LOW`**

All 560 requested metric scalars across all 70 predictor–seed combinations (`350` raw OOF Parquet files) were independently recomputed directly from raw OOF files using NumPy, pandas, and PyArrow **without importing `whatsllm.experiments.r10.evaluate`**, matching `research/NTL-R10/metrics.csv` with **`0.0` maximum absolute FP64 discrepancy**. All 178 nodes of the true-nested `R10-F03` provenance DAG passed fold-isolation verification with zero overlap, all 186 paired bootstrap rows passed exact uniqueness and numeric checks, and all v1/v2 polish items were closed and re-verified in v3.

---

## 2. Independent Raw-OOF Metric Recalculation (`350` Parquets, `70` Predictor–Seed Pairs)

- **Structural Checks**: Every predictor–seed pair contained exactly `900` unique IDs, `5` folds (`180` rows/fold), `18` canonical classes (`50` rows/class), and `50` prompts (`1` row/class/prompt), with IDs, prompt keys, folds, and labels matching `r08_Row10_B8` identically.
- **Probability Integrity**: All stored probability axes were finite, nonnegative, bitwise identical across axes, with max raw FP64 row-sum drift `8.881784197001252e-16`.
- **Bitwise Parity (`R10-S00` vs `R10-H00_linear`)**: `max_abs_diff = 0.0` across both seeds (`20261207` and `20261208`).

| Metric | `R10-H02_cond` (Raw = CSV) | `r08_Row10_B8` (Raw = CSV) | Exact Matches | Max Abs FP64 Diff |
|---|---:|---:|---:|---:|
| Hits / 900 | `384` | `411` | `70 / 70` | `0.0` |
| Balanced Accuracy (`BA_18`) | `0.42666666666666664` | `0.4566666666666666` | `70 / 70` | `0.0` |
| Multi-class Log Loss (`1e-12` floor) | `1.6906726777870784` | `1.6304149365639862` | `70 / 70` | `0.0` |
| Mapped 3-Group Accuracy | `0.9166666666666666` | `0.9288888888888889` | `70 / 70` | `0.0` |
| Sum-Prob 3-Group Accuracy | `0.9322222222222222` | `0.9322222222222222` | `70 / 70` | `0.0` |
| 6-Vendor Family Accuracy | `0.7522222222222222` | `0.7688888888888889` | `70 / 70` | `0.0` |
| Within-Group Errors | `441` | `425` | `70 / 70` | `0.0` |
| Cross-Group Errors | `75` | `64` | `70 / 70` | `0.0` |

---

## 3. Independent Paired Prompt-Cluster Bootstrap Verification (`2,000` Draws, `PCG64(20261207)`)

- Independent draw hash matched every published row.
- Across all `186` rows of refreshed `research/NTL-R10/paired_bootstrap.csv`: **`0` duplicate `(model, seed, reference, reference_seed)` keys**, all `43` previously mislabeled `seed=20261208` rows verified exact (`43 / 43`), `bootstrap_seed = 20261207` preserved separately, and both seeds of `R10-S01 vs R10-S03` verified exact.
- Maximum LL CI endpoint FP64 rounding discrepancy across all verified contrasts: `6.938893903907228e-18`.

| Contrast (seed `20261207` unless noted) | `ΔHits` | `ΔLL` | 95% Hits CI | 95% `BA_18` CI | 95% LL CI | Ties | Status |
|---|---:|---:|---|---|---|---:|---|
| `R10-H02_cond` vs `r08_Row10_B8` (Primary) | `-27` | `+0.060258` | `[-45, -9]` | `[-0.05000, -0.01000]` | `[+0.008964, +0.114522]` | `2` | Exact (`3.47e-18`) |
| `R10-H02_cond` vs `R10-H00_cond` | `-3` | `+0.004797` | `[-21.025, +16]` | `[-0.02336, +0.01778]` | `[-0.021917, +0.032539]` | `98` | Exact |
| `R10-H02_cond` vs `R10-H03_cond` | `-14` | `+0.021419` | `[-31, +4]` | `[-0.03444, +0.00444]` | `[-0.008762, +0.055645]` | `31` | Exact |
| `R10-H02_cond` vs `R10-H04_cond` | `-18` | `+0.077301` | `[-43, +7]` | `[-0.04778, +0.00778]` | `[+0.037744, +0.117536]` | `21` | Exact |
| `R10-P02` vs `R10-P01` | `+10` | `-0.017707` | `[-10.025, +30]` | `[-0.01114, +0.03333]` | `[-0.031693, -0.003691]` | `50` | Exact (`6.94e-18`) |
| `R10-P02` vs `R10-P02_mean` | `+2` | `-0.003034` | `[-6, +9.025]` | `[-0.00667, +0.01003]` | `[-0.005306, -0.000909]` | `162` | Exact |
| `R10-P02` vs `R10-P02_uniform` | `+9` | `-0.012971` | `[-11, +28]` | `[-0.01222, +0.03111]` | `[-0.030621, +0.004695]` | `42` | Exact |
| `R10-P02` vs `R10-H02_cond` | `+15` | `-0.077751` | `[-4, +34]` | `[-0.00444, +0.03778]` | `[-0.125261, -0.031399]` | `25` | Exact |
| `R10-P02` vs `r08_Row10_B8` | `-12` | `-0.017493` | `[-25, 0]` | `[-0.02778, 0.00000]` | `[-0.024123, -0.010892]` | `22` | Exact |
| `R10-F03` vs `R10-F03_B0` | `+5` | `-0.068621` | `[-6, +17]` | `[-0.00667, +0.01889]` | `[-0.088283, -0.045930]` | `84` | Exact |
| `R10-F03` vs `R10-F03_fixed` | `+5` | `-0.485652` | `[-6, +17]` | `[-0.00667, +0.01889]` | `[-0.596391, -0.389217]` | `84` | Exact |
| `R10-S01` vs `R10-S00` (`20261207` / `08`) | `-8` / `+3` | `+0.068880` / `+0.082251` | `[-23, +8]` / `[-13, +19]` | `[-0.02556, +0.00889]` / `[-0.01444, +0.02111]` | `[+0.04252, +0.09664]` / `[+0.05944, +0.10703]` | `86` / `89` | Exact |
| `R10-S01` vs `R10-S02` (`20261207` / `08`) | `+57` / `+59` | `-0.482459` / `-0.453722` | `[+36, +78.025]` / `[+39, +78.025]` | `[+0.04000, +0.08669]` / `[+0.04333, +0.08669]` | `[-0.54786, -0.41382]` / `[-0.51283, -0.39156]` | `0` / `0` | Exact |
| `R10-S01` vs `R10-S03` (`20261207` / `08`) | `0` / `0` | `+0.021638` / `+0.021504` | `[0, 0]` / `[0, 0]` | `[0, 0]` / `[0, 0]` | `[+0.01500, +0.02943]` / `[+0.01503, +0.02908]` | `2,000` / `2,000` | Exact |

---

## 4. True-Nested `R10-F03` DAG, Manifest & `R10-H02_cond` Blend Provenance

- **F03 DAG (`track_f_nested_dag.json`)**: Verified `178` DAG nodes — `45` distinct carrier fits (`3` voters × `15` splits), `30` inner pair fits producing `60` directed slices, `10` calibration fits (`5` outer folds × `2` arms, each strictly `720` rows from `12` double-excluded slices), and `15` outer fits with `15` prediction slices. Zero overlap with excluded folds across all IDs and prompt keys.
- **Manifests & Hashes**: All `7` stage manifests `COMPLETE`; all `14` upstream bindings, implementation hashes, and all `372` locally present output hashes verified. (`20` intermediate `.npz` carriers remain safely archived on the isolated remote host.)
- **`R10-H02_cond` Order of Operations**: Independent replay of average-before-blend from both raw standalone seeds and `r08_Row10_B8` matched the stored aggregate within `5.551115123125783e-16` (whereas averaging the two blended children differed by up to `0.10886`, confirming registered average-before-blend execution).

---

## 5. Closure Log of v1 & v2 Findings

| Finding | Severity | Resolution | Verified In |
|---|---|---|---|
| `paired_bootstrap.csv` candidate `seed` overwritten by fixed `20261207` draw seed on 43 `seed=20261208` rows + omitted `R10-S01 vs R10-S03` | `MEDIUM` / `LOW` | Fixed in `evaluate.py:715, 893–900, 1303` (Fix 12); locally refreshed `paired_bootstrap.csv` from exact `350` verified `run-003` OOFs (`0` duplicate keys, `43/43` exact, both `S01 vs S03` rows exact) | Sol v2 (`PASS`) |
| Pre-softmax nonfinite (`-inf`) logit validation gap in `_FreshRow10Fitter` and `_FreshH02Fitter` (second forward pass) | `MEDIUM` | Fixed in `run.py:1149` (Fix 12) and `run.py:1281–1323` (Fix 13: single forward pass per member, finite check on all router & expert logits pre-softmax, stateful regression tests in `test_r10_evaluate.py:1342–1406`) | Sol v3 (`PASS`) |
| `failure_report.md` attribution of `429/466` vs `430/465` (`R10-H04_cond` vs `R10-H04`) & remote home-relative path in `failure_report.md` / `resource_ledger.json` | `LOW` | Clarified exact seed-`20261207` `R10-H04_cond` vs `R10-H04` counts and replaced home-relative paths with project-relative / `remote_isolated_project_root` | Sol v3 (`PASS`) |
| Serialization, Security & Privacy | `AUDIT` | Zero `pickle`/`joblib` usage (`allow_pickle=False` only), zero host-home absolute paths, IP, credential, or raw-text leaks, all `63,000` OOF records & manifests tagged `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`; all `14` `CODE_AND_TEST_INVENTORY.json` SHA-256 hashes verified (`105` local tests `OK`, `1` remote-only skip passed `17/17 OK` on remote) | Sol v1–v3 (`PASS`) |
