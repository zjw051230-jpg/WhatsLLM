# NTL-R10 Failure, Incident & Limitation Report

- **Experiment**: `NTL-R10` (`run-003`)
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`

---

## 1. Scientific Negative Findings & Falsified Hypotheses

1. **Primary Endpoint Falsified (`R10-H02_cond`)**:
   - `R10-H02_cond` scored `384 / 900` (`42.67% BA`, `LL = 1.690673`) vs frozen incumbent `r08_Row10_B8` (`411 / 900`, `45.67% BA`, `LL = 1.630415`) — a `-27 hit` (`95% CI [-45, -9]`) and `+0.060258 LL` (`CI [+0.008964, +0.114522]`) regression.
   - All four matched controls (`H00_cond = 387`, `H00_linear_cond = 388`, `H01_cond = 387`, `H03_cond = 398`, `H04_cond = 402`) beat `H02_cond`, and `H_joint_cond` dropped further to `380 / 1.7054`.
   - Root cause: combining a weaker 296-D frozen-embedding standalone carrier (`338–367` standalone hits, severe overconfidence at `58.44%` mean max probability) with unattenuated fixed-`alpha = 0.5` semantic-group geometric pooling caused `179` top-2 sibling reversals (`58` rescues vs `85` losses).
2. **Zero Promotion Candidates**:
   - Zero of `51` ranked candidates in `CANDIDATES.json` reached the Practical Gate (`>= 420 hits`, `ΔLL <= +0.02`) or Strong Gate (`>= 423 hits`, paired 95% BA CI lower bound `> 0`). The optional GPU DeBERTa feasibility pilot was properly gated off (`gpu_pilot_triggered = false`).
3. **Top-3 Hard Rerank (`R10-P03`) Regression**:
   - `R10-P03` (`388 / 1.647278`) lost `-1 hit` and `+0.016650 LL` (`CI [+0.00510, +0.02806]`) relative to full-graph `R10-P01` (`389 / 1.630629`). Restricting to incumbent top-3 (`77.0%` coverage = `693/900`, `0` out-of-set fallbacks) eliminated `3` out-of-top-3 recoveries while worsening LL on covered rows (`1.3116 -> 1.3360`).
4. **Linear Daumé Source Splitting (`R10-S01`) Negative Result**:
   - `R10-S01` (`347 / 359`, `LL 1.9760 / 1.9708`) underperformed both pooled `R10-S00` (`355 / 356`, `LL 1.9071 / 1.8885`) and the sham-source capacity control `R10-S00_cap` (`353 / 354`, `LL 1.9164 / 1.9149`) on log-loss across both seeds (`+0.0596 / +0.0558 LL` vs `S00_cap`, CIs strictly positive), driven by increased overconfidence (`58.1%` mean max prob vs `38.6–39.9%` BA).

---

## 2. Methodological & Diagnostic Limitations

1. **Dev-50 Repeated Selection Bias**: Dev-50 (`50` prompts × `18` classes = `900` rows) has been reused across R06–R10. Paired prompt-cluster bootstrap intervals (`2,000` draws, `PCG64(20261207)`) quantify clustered sampling uncertainty conditional on Dev-50 and do not adjust for cross-round selection or multiple secondary comparisons.
2. **Single-Carrier Attribution Scope**: R10's 296-D frozen-embedding ceiling is empirical; the design did not isolate 296-D PCA compression separately from frozen backbone representations vs B8's multi-view lexical/byte/generative features.
3. **`R10-H04` Single Seeded Partition & `router_group` Axis Note**: `H04` tested one seeded random 7/4/7 partition; its advantage over `H02_cond` demonstrates reduced destructive sibling overrides rather than a universal random-partition theorem. Additionally, in `group_confusion.json`, `R10-H04_cond` (seed `20261207`)'s stored `router_group` matrix aligns semantic group truth against random-head indices (`diagonal = 429`), whereas its native-partition router accuracy reconstructed from raw OOFs is `466 / 900` (`51.78%`; standalone `R10-H04` at seed `20261207` has `430` stored / `465` native).
4. **`R10-F03` Boundary Temperature & Roster Scope**: Joint nested calibration converged to `A = 0.500` (lower bound of `[0.5, 1.5]`) in all 5 outer folds (`B = 0.169–0.189`), indicating that optimal anchor softening may lie below `0.5` on this fresh 3-voter panel. `F03` validates complementarity only for its 3-voter fresh panel, not historical B8 (whose double-excluded inner lineage is unavailable).
5. **`R10-S00_cap` Effective Branch Mass**: While `S00_cap` matches `S01`'s `16,038`-parameter Daumé architecture, random sham-source assignment allocates `~18.4–19.4%` effective mass to the official branch vs `66.67%` in true-source `S01`, making it an architectural capacity control rather than a mass-identical isolation.
6. **Remote Intermediate Carrier Storage**: Twenty intermediate `.npz` carrier files (`~200 MB`) generated during `run-003` remain safely preserved on the isolated remote host (`runs/NTL-R10/run-003/carriers/`) rather than pulled locally, to avoid unnecessary transfer while all `350` raw OOF Parquets and the complete `track_f_nested_dag.json` were pulled and independently SHA-256 verified locally.

---

## 3. Engineering & Execution Incidents (All Resolved Before Final Sign-Off)

| Incident / Fix | Stage / Component | Root Cause | Resolution & Verification |
|---|---|---|---|
| **Pre-Run Sol Audit (`Fix 1–7`)** | Contracts / H / P / F / S / Eval / Run | 14 pre-run audit findings (`8 HIGH`, `6 MEDIUM`) including F03 45-carrier roster, H02 average-before-blend order, FP64 floor ULP repair, `P02InnerFitCache` 10-fit sharing, malformed GPU guard | All 14 closed and verified by `GPT-6.2 Sol (high)` v5 (`APPROVED_FOR_REMOTE_SMOKE_AND_RUN`, `0 HIGH`) |
| **`Fix 8`** | Remote cache preflight (`contracts.py:1337`) | `f3_layer_diagnostics.json` nested metadata under `cache_audit` key | Unwrapped `raw.get("cache_audit", raw)`; remote `test_r10_contracts.py` passed `17/17 OK` (`0` skips) on real 1.6 GB R07 cache |
| **`Fix 9` (`run-001` fail)** | Remote `track_h` (`run.py:338–355`) | Carrier persistence path formatting and non-`int64` `official_only` index dtype | Scoped carrier paths cleanly to `runs/NTL-R10/run-NNN/carriers/` and cast indices to `np.int64` |
| **`Fix 10` (`run-002` stop)** | Remote `track_s` (`run.py:865, 885`) | Referenced nonexistent `state.fit_ids` attribute on `CarrierState` | Passed canonical training ID lists verified against `fit_id_sha256`; `track_s` passed in `105.8s` |
| **`Fix 11` (`run-002` stop)** | Remote `track_f_nested` (`run.py:1126`) | FP32 `torch.softmax(logits, dim=-1)` row sums drifted `~1e-7`, tripping `track_f_fusion.py`'s `atol=1e-8` FP64 guard | Added FP64 probability guard & FP64 softmax across `_FreshRow10Fitter`, `_FreshC02Fitter`, `_FreshH02Fitter`; full 7-stage `run-003` completed with `RC=0` in `33m 44s` |
| **`Fix 12` (Post-Audit Polish)** | `evaluate.py:715,893,1303` & `run.py:1149,1290` | Sol final audit (`0 HIGH, 2 MEDIUM, 2 LOW`) caught: (1) `**bootstrap` overwriting candidate `seed` with fixed RNG `20261207` on 43 `seed=20261208` rows + omitted `S01 vs S03`; (2) `-inf` logit accepted post-softmax in synthetic Row10/H02 test | Separated `seed` vs `bootstrap_seed`, added matching-seed `R10-S01 vs R10-S03`, rejected nonfinite logits pre-softmax, added regression tests (`29/29 OK`), regenerated `run-003` local evaluation, and passed Sol v2 sign-off |
