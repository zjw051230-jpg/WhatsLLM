# NTL-R07 Independent Read-Only Audit Report (`SOL_REVIEW.md`)

- **Auditor**: `GPT-6.2 Sol (high)`, fresh independent `--sandbox read-only` context (`oai_acct_3`)
- **Tasks**:
  - Pre-fit v1 + v2 (`ntl-r07-sol-prefit-v1`, `ntl-r07-sol-sr-recheck-v2`, `thread_id=01a26086-bd0c-7de3-980e-f96281d22d07`, `645s` total) — **PASS** after Luna Max resolved `HIGH 2` (SR shuffled CE batch coupling) and `LOW 5` (bit-exact `16,200/16,200` FP32 init identity, `2.33e-10` two-pass grad parity).
  - Final R07 Audit (`ntl-r07-sol-final-r07`, `thread_id=01a260cc-7f14-7992-897c-faebb83db40e`, `565s`, `2026-12-11 00:41 CST`) — **`0 HIGH` findings**; all numerical metrics, unit tests, SHA-256 digests, and zero-leakage boundaries independently verified.
- **Scope Clearance**: Verified numerical results cleared for **`LOCAL_RESEARCH_ONLY`** use. Competition submission status remains strictly **`NOT_SUBMISSION_CLEARED`**. Official `train.csv` and all 100 Holdout/Lockbox prompts were never opened, read, or hashed.

---

## 1. Independently Verified Invariants & Exact FP64 Replay

1. **Unit Tests**: **`30/30 PASS`** (`test_r07_contracts.py` + `test_r07_astra_patch_metric.py` + `test_r07_astra_sibling_adapter.py` + `test_r07_astra_event_edges.py` + `test_r07_astra_panel_eval.py`; `0` failures, `0` skips; plus earlier `34/34` pre-fit suite including `astra_replay` & `astra_patch_cache` & `astra_event_cache`).
2. **Independent NumPy FP64 Replay (Zero Evaluator Import)**: Rebuilt all **65 predictors** directly from the 13 historical Wave-1 OOFs and 20 final panel inputs; verified ID/fold/label alignment, probability validity, all headline metrics, 18×18 confusion matrices, per-class recalls, 3×3 transitions, and all 130 paired prompt-cluster bootstrap estimates & 95% CIs:

| Predictor | Hits (/900) | BA | Macro-F1 | LL ↓ | Within | Cross | Folds > `7g` | Audited Errors (`G→C / C→G / K→O / K→C / Gem38↔37 / GPT→luna / Op48→46`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `7g` | 371 | 0.412222 | 0.398404 | 1.761810 | 302 | 227 | 0/5 | `66 / 18 / 24 / 9 / 36 / 27 / 14` |
| `B8` | 384 | 0.426667 | 0.415488 | 1.797506 | 289 | 227 | 4/5 | `64 / 21 / 22 / 8 / 35 / 27 / 13` |
| `B8_plus_A2_ctrl_random_neg_supcon` | **406** | **0.451111** | **0.441634** | **1.698715** | **288** | **206** | **5/5** | **`49 / 17 / 19 / 7 / 34 / 19 / 9`** |
| `B8_plus_ctrl_deberta_shuffled_res_off` | 394 | 0.437778 | 0.424522 | 1.763535 | 286 | 220 | 4/5 | `66 / 18 / 20 / 9 / 36 / 28 / 15` |
| `7g_plus_A2_ctrl_random_neg_supcon` | 392 | 0.435556 | 0.425781 | **1.665540** | 298 | 210 | 4/5 | `49 / 18 / 20 / 7 / 36 / 20 / 10` |
| `B8_plus_ctrl_whole_only_softnap` | 390 | 0.433333 | 0.420946 | 1.784733 | **280** | 230 | **5/5** | `65 / 21 / 21 / 6 / 35 / 23 / 15` |
| `Portfolio_NP_CT_SR_drop_CT` | 388 | 0.431111 | 0.417816 | 1.772068 | 292 | 220 | 3/5 | `68 / 17 / 20 / 10 / 37 / 27 / 16` |
| `Portfolio_NP_CT_SR` | 350 | 0.388889 | 0.382245 | 1.785795 | 310 | 240 | 0/5 | `63 / 22 / 23 / 8 / 27 / 17 / 10` |
| `B8_plus_R_CT` | 343 | 0.381111 | 0.376279 | 1.810885 | 310 | 247 | 0/5 | `62 / 24 / 23 / 9 / 28 / 19 / 10` |

- **Additional Sol Replay Insight**: Champion `B8 + A2_ctrl_random_neg_supcon` vs `7g` achieved **`103` rescues vs `68` spoils (`+35` net)** with summed `ΔLL = -56.7856`, improving log-loss in **all four `7g` margin quartiles**.
- **SHA-256 & Lineage Audit**: `panel_eval_final/artifact_manifest.json` (`27775a7abe17de9e481b889cd51d0b17dc8f0e4d333b8821f65342777c5e0e1d`) and `report.json` (`2a3b0202b55e5773fc4830d5253952286285008538bd2ddbe52318dacaa90c8e`) matched all 4 recorded digests; canonical CSVs matched byte-for-byte. All 6 SR canonical OOFs matched 30 source fold parquet files from 10 fold runs (`≤ 4.45e-16` error, `0` argmax diffs), and all 10 SR training-margin ID sets contained **zero outer validation IDs**.
- **Leakage & Security Scan**: Zero raw competition text, zero row-level truth labels, zero credential/IP strings, zero pickle payloads across all aggregate reports/tables; `$0.00` incremental paid cloud spend recorded.

---

## 2. Final Sol Findings & Resolution Disposition (`0 HIGH`)

| # | Severity | Sol Finding | Disposition / Resolution |
|---|---|---|---|
| 1 | MEDIUM | Checkpoint 3 fitted-weight cold reload unverified locally because fitted SR `.safetensors` adapters (20 files), CT fold `.npz` (5), and NP fold `.npz` (15) remain on remote L40 `~/文档/WLLM/` rather than duplicated locally; `report.json` `manifest_config_sha256` is null (CLI `--oof` flags used). | **Accepted / Documented** — Large fitted weights intentionally remain on remote L40 to obey user's bandwidth cap; all 5 CT folds (`0.0` diff), 5 NP folds, and 10 SR folds ran live cold-reload parity checks on L40 during training. Local full-weight reload remains a prerequisite before any future submission clearance. |
| 2 | MEDIUM | `R07_RESEARCH_DECISION.md` & `EXPERIMENT_REGISTRY.json` over-generalized SR `residual_off` (improved both `B8` blends and `matched` standalone `279→286`, but reduced `shuffled` standalone `312→305`) and stated `~1.1e-7` vs max observed `1.80e-7` family-mass diff. | **FIXED** in `R07_RESEARCH_DECISION.md` and `EXPERIMENT_REGISTRY.json`. |
| 3 | MEDIUM | Explicitly distinguish the Dev shortlist (`406` hits, `+3.89 pp` vs `7g`) from Astra-1's strict `B8`-relative portfolio gate (`[-0.0011, +0.0489]` crosses zero -> `promotion_rule_pass = False` in `metrics.csv`). | **FIXED** in `R07_RESEARCH_DECISION.md` and `CANDIDATES.json`. |
| 4 | MEDIUM | Qualify mechanism claims (`103` rescues / `68` spoils; topic memorization / patch saturation / format-stress split framed as working hypotheses), note CT permutation/ablation arms live in native `ct_fit/run_v1/report.json`, and specify completed vs deferred Track D variants. | **FIXED** in `R07_RESEARCH_DECISION.md` and `EXPERIMENT_REGISTRY.json`. |
| 5 | MEDIUM | `astra_panel_eval.py:372,392` hashes caller-supplied residual path before validating suffix (all actual inputs were within scope). | **Logged for Next Hardening Pass** (non-blocking for verified frozen R07 artifacts). |
| 6 | LOW | Three copy-precision items: `prob_ll_lt_0 = 0.3445` (not `0.36`) in `CANDIDATES.json`; qualify `within = 280` as lowest among `7g`/`B8`-based ensembles; clarify ModernBERT `+11` hits (`+1.22 pp`) vs `7g + flat_ce`. | **FIXED** in `CANDIDATES.json`, `R07_RESEARCH_DECISION.md`, and `EXPERIMENT_REGISTRY.json`. |
| 7 | LOW | Self-comparison LL draw fraction roundoff (`0.0305` / `0.47` vs `0.0`) from extra normalization at `astra_panel_eval.py:750`. | **Logged for Next Hardening Pass** (cosmetic self-comparison rows only; all cross-predictor CIs exact). |
