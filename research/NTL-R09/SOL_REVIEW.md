# NTL-R09 Independent Sol Audit Record (`SOL_REVIEW.md`)

> **Auditor**: `GPT-6.2 Sol (high)` · **Sandbox**: `read-only` · **Task ID**: `ntl-r09-sol-final-r09` · **Thread ID**: `01a268a0-a58c-74f3-8cc3-7c0838911fa6` · **Elapsed**: `538s` · **Scope**: `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`

---

## 1. Pre-Run Audit Trail (4 Rounds -> `0 HIGH` Approved Before Launch)

1. **`ntl-r09-sol-prerun-v1`** (`GPT-6.2 Sol high`, `570s`): Identified 17 concrete wiring/math/safety findings (`10 HIGH`, `7 MEDIUM`) prior to remote execution.
2. **`ntl-r09-sol-prerun-v2`** (`GPT-6.2 Sol high`, `378s`): Confirmed `10 RESOLVED`, `7 PARTIAL`, `0 OPEN`; flagged 6 remaining HIGH integration findings (`#3, #4, #8, #10, #11, #16`).
3. **`ntl-r09-sol-prerun-v3`** (`GPT-6.2 Sol medium`, `226s`): Confirmed `16/17 RESOLVED`; only `#3` (cross-backend Track A shard resume) remained.
4. **`ntl-r09-sol-prerun-v4`** (`GPT-6.2 Sol medium`, `112s`): Verdict **`APPROVED_FOR_REMOTE_SMOKE_AND_RUN`** (`17/17 RESOLVED`, `0 HIGH` blockers).
5. **`ntl-r09-sol-order10-check`** (`GPT-6.2 Sol medium`, `196s`): Post-`run-000` micro-review of `Order 10` (`_dag_parts` dict/object DAG helper & `R09-A06__B8_overlay` dedup) -> **`PASS` (`0 HIGH`)**.

---

## 2. Final Independent Read-Only Audit (`ntl-r09-sol-final-r09`)

### 2.1 Independent Raw-OOF-to-Score FP64 Replay (Without Importing `r09/evaluate.py`)
- **Result**: **PASS (Exact Integer Parity; Max FP64 Delta = `8.88e-16`)**
- Reconstructed all **81 predictors** (`75` R09 predictors + `6` archived anchors), **1,458 per-class rows**, **81 confusion matrices**, and **345 complete paired contrasts** (`2,000` PCG64 prompt draws, `int64` hit sums) directly from frozen Dev-50, archived R07/R08 inputs, and all **63 pulled R09 Parquet files**.
- Verified all **63 pulled Parquet files** against **11 stage manifests**, all **9 upstream digest references**, both run inventory digests, all **20 entries in `CANDIDATES.json`**, and all **14 source/test file SHA-256 digests, byte sizes, and line counts**.
- Verified AST safety across all **8 R09 source modules**: `0` `pickle`/`joblib` imports or calls, `0` `unlink`/`remove`/`rmtree` calls, all `5` NumPy loads explicitly set `allow_pickle=False`.
- Verified **0 raw prompt/response/passage payloads**, **0 credential patterns**, and **0 host IPs** across all 15 deliverables (including in-memory exact matching against approved Dev passages).
- Confirmed Track B fail-closed stop (`run-002` `track_b_pilot/stage_manifest.json`: `206.73s`, physical `cuda:4`, process-local `cuda:0`, `PILOT_STOPPED / CAP_REFUSED`; `track_b`: `PILOT_GATE_NOT_PASSED`, `0` artifacts).

### 2.2 Independently Replayed Key Numbers
- **Frozen Anchors**: `r08_Row10_B8` `411 / 0.456667 / 0.768889 / 1.6304149365639862` (folds `[83,71,89,81,87]`); `ref_C9` `406 / 0.451111 / 0.771111 / 1.698714506924183`; `ref_B8` `384 / 0.426667 / 0.747778 / 1.7975063144648304`; `ref_7g` `371 / 0.412222 / 0.747778 / 1.761809650250592`.
- **Track D (Seed `20261207`)**: Raw B8 overlay `406 / 0.451111 / 0.757778 / 1.634114711887732` (`dHits -5`, `95% CI [-19, +8]`, `dLL +0.0036997753`); Frozen Primary Temperature B8 overlay `397 / 0.441111 / 0.755556 / 1.7469752384552384` (`dHits -14`, `95% CI [-31, +2]`, `dLL +0.1165603019`, `frac_neg = 0.9395`).
- **Track A Order Contrasts**: `A02 vs A01` `+23 / +23 hits` (`dLL -0.417863 / -0.271581`); `A02 vs A03` `+4 / +29 hits` (`2/5` nonnegative folds `[-1,+6,-6,-2,+7]` on seed 1, `5/5` folds & `CI [+7, +49]` on seed 2).
- **Track C & Nested Panel**: `C05` seed 2 `287 / 0.318889 / 0.692222 / 1.871376775`; `C05` seed 1 B8 overlay `382 / 0.424444 / 0.757778 / 1.741532675`; `G_r09_3voter_temp` `374 / 0.415556 / 0.745556 / 1.750808077` vs `LOO_track_C` `357 / 0.396667 / 0.708889 / 1.968939792` (`+17 hits`, exact CI `[1.975, 34]`, `dLL -0.2181317149`).

---

## 3. Audit Findings & Closure Log (100% Closed Prior to Bundle Sealing)

| # | Severity | Sol Finding | Resolution Applied | Status |
|---|---|---|---|---|
| 1 | **HIGH** | Remote account name exposed in absolute `resource_ledger_path` at `report.json:5486` (`evaluate.py:1600`). | Patched `src/whatsllm/experiments/r09/evaluate.py` (`Order 11` + regression test) to always emit project-relative POSIX path `runs/NTL-R09/resource_ledger.json`; redacted all persisted `report.json` copies; refreshed `CANDIDATES.json` `source_report_sha256` and `CODE_AND_TEST_INVENTORY.json`; enforced absolute home-directory path rejection in final ZIP byte scan (also normalizing one local link at `R09_DESIGN_MEMO.md:211` in the ZIP release copy while keeping the frozen on-disk memo hash intact). | **CLOSED** |
| 2 | MEDIUM | Track D wording mischaracterized simple effect as negative interaction and calibration as sharpening (actual DiD `+1 / -1 hit`; recovered `u = 1/T ∈ [0.353, 0.397]` softened 9th voter). | Rewrote Track D mechanistic diagnosis in `R09_RESEARCH_DECISION.md` and `failure_report.md` with exact DiD CIs and Astra/Sol recovered inverse temperatures (`61%–64%` voting-weight softening). | **CLOSED** |
| 3 | MEDIUM | Decision memo attributed `G_r09` Track C gain to `C05` (actually `R09-C02` in all 5 folds; `C05` excluded from `G_r09`) and merged `C02`/`C05` overlay stats. | Separated `R09-C02` (`LL 1.738768`, `+0.889 pp` fam acc, 5/5 folds in `G_r09`) from `R09-C05` (`LL 1.741533`, `+1.000 pp` fam acc, `~0.014` standalone LL gain vs `C01`) across both reports. | **CLOSED** |
| 4 | MEDIUM | Track A order gate missed on seed `20261207` (`+4 hits`, `2/5` nonnegative folds `[-1,+6,-6,-2,+7]`) while passing seed `20261208` (`+29 hits`, `5/5` folds); `evaluate.py` abbreviated lookup left seed-1 fold list empty in `mechanism_ablation.json` and omitted `C05` JSON mechanism verdicts. | Corrected prose in `failure_report.md`, `R09_RESEARCH_DECISION.md`, and `SOL_REVIEW.md` to exact `2/5` nonnegative folds on seed 1 (`5/5` on seed 2); documented the non-blocking JSON formatting omissions (all underlying scores and paired bootstrap contrasts in `paired_bootstrap.csv` are verified exact). | **CLOSED (PROSE + DOCUMENTED)** |
| 5 | MEDIUM | `86.14 min` in `CANDIDATES.json` was linear `900/36` scaling rather than persisted p95/reserve pilot forecast; full `g_r09` DAG stayed on remote (outside 20 MB compact pull). | Relabeled `linear_900_over_36_scaling_reference_minutes` explicitly in `CANDIDATES.json` and both reports, noting the live p95/reserve gate in `track_b_condlik.py:1738–1777` and remote-only large lineage JSONs. | **CLOSED** |
| 6 | LOW | Compute sum overstated (`9,958s / 2.77h` vs exact `8,958.04s / 2.49h`) and wording implied Track B ran end-to-end. | Corrected to exact `8,958.04s` (`2.49h`) and explicit Track B pilot-stop wording in `R09_RESEARCH_DECISION.md`. | **CLOSED** |
| 7 | LOW | `failure_report.md` mislabeled `R09-A05` as 1D CNN instead of hierarchical Markov scoring. | Corrected `failure_report.md` to deterministic hierarchical Markov scoring (`R09-A05`) with seed-varying permutation controls. | **CLOSED** |
| 8 | LOW | `quota_ledger.json` pre-audit Cockpit cached snapshot showed `oai_acct_2` bound without explaining post-reset cache state. | Added explicit explanatory note to `research/NTL-R09/quota_ledger.json`. | **CLOSED** |

---

## 4. Final Independent Sign-Off (`ntl-r09-sol-final-v2`)

- **Task ID**: `ntl-r09-sol-final-v2` (`GPT-6.2 Sol medium`, read-only, `180s`, thread `01a268a0-a58c-74f3-8cc3-7c0838911fa6`)
- **Verdict**: **`PASS (0 HIGH)`**
- **Verified**:
  - `src/whatsllm/experiments/r09/evaluate.py:1584–1590` emits project-relative POSIX `runs/NTL-R09/resource_ledger.json`; all three `report.json` copies contain zero absolute home-directory paths or remote account identifiers.
  - `CANDIDATES.json` matches top-level `report.json` (byte-identical to `aggregates/run-002/report.json`; sanitized SHA-256 `1efc35fba1ff...`, with historical pre-redaction `run-002/run_manifest.json` hash preserved untouched in `runs/` and excluded from sanitized report claims).
  - All 14 source/test inventory SHA-256s, byte counts, and line counts match disk (`98` local tests: `97` PASS / `1` remote-cache skip; `15/15` remote real-cache PASS).
  - Independent replay confirmed exact Track D DiD (`+1 / -1 hit`), recovered inverse temperatures (`0.3624–0.3926` / `0.3530–0.3970`), `R09-C02` 5/5 panel recovery, `C02`/`C05` overlay separation, `R09-A05` deterministic hierarchical Markov scoring, Track A `2/5` (seed 1) vs `5/5` (seed 2) nonnegative fold counts, Track B `206.73s` `CAP_REFUSED`, and `8,958.04s` (`2.49h`) compute sum.

