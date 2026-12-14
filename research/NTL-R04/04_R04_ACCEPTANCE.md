# NTL-R04 — Acceptance, Audit Trail & Hard Gate Verification

- **Final Status**: **`R04_BASELINES_READY_FOR_CONTROLLER_REVIEW`**
- **Independent Read-Only Audit Verdict**: **`PASS`** (GPT-6.2 Sol, `ntl-r04-sol-review-v4`, `0` risks/blockers)
- **Unit Test Suite**: **`51 / 51 PASS`** (`27` R03 + `24` R04 & regression tests)
- **Lockbox Status**: **`SEALED`** (`0` openings across `149` verified access log entries; sentinel absent)

---

## 1. Closure of NTL-R03 Final 6 Fixes (Verified by Sol)

Resuming Sol's NTL-R03 audit thread (`01a24d4b-c6d1-7d41-8da7-09ae53a2ad2b`), all 6 closing items from R03 were independently verified in read-only mode:

| R03 Item | Target Module | Initial Check (`v1`) | Final Verification |
|---|---|---|---|
| 1. Canonical digest authentication & whole-prompt swap rejection | `src/whatsllm/lockbox.py` | `VERIFIED` | **VERIFIED** (`v1`) |
| 2. Legacy path traversal normalization (dot-segments fail closed) | `src/whatsllm/lockbox.py` | `VERIFIED` | **VERIFIED** (`v1`) |
| 3. Companion/source audit zero raw-text leakage (including unmapped labels) | `src/whatsllm/audit_public_data.py:358-386` | `FAILED` (unmapped label verbatim) | **VERIFIED** (`v2` — hashed as `sha256:...`) |
| 4. Empty-source audit clean table generation | `src/whatsllm/audit_public_data.py` | `VERIFIED` | **VERIFIED** (`v1`) |
| 5. Stress fixture sequential composite shift & distinct incomplete groups | `src/whatsllm/stress.py:36-40,181-215` | `FAILED` (small prompt / dup IDs) | **VERIFIED** (`v3` — eligible-prompt filter + duplicate-ID rejection) |
| 6. Structured R06 preregistration, atomic single-opening sentinel & seal | `src/whatsllm/lockbox.py:294,348-377` | `VERIFIED` | **VERIFIED** (`v1`–`v4`, `0` openings) |

---

## 2. Independent Read-Only Review Trail (GPT-6.2 Sol)

All four Sol review turns ran strictly in `--sandbox read-only` on the same persistent `sol_review` thread (`01a24d4b-c6d1-7d41-8da7-09ae53a2ad2b`). Per Anti-Codex token accounting rules, `output_tokens` and `reasoning_output_tokens` are reported separately and NEVER summed:

| Task ID | Model / Effort / Sandbox | Elapsed | `input_tokens` (`cached`) | `output_tokens` | `reasoning_output_tokens` | Verdict & Key Outcome |
|---|---|---:|---:|---:|---:|---|
| `ntl-r04-sol-review-v1` | `gpt-6.2-sol` / `high` / `read-only` | `323s` | `6,718,365` (`6,462,720`) | `22,806` | `2,810` | `FAIL` — All 9 OOFs & 6 analysis outputs reproduced; flagged fit-text authentication, unrestricted pickle/joblib deserialization, M5b CLI save, M3 resume binding, B00 infer, RSS unit, and 2 R03 synthetic edge cases |
| `ntl-r04-sol-review-v2` | `gpt-6.2-sol` / `high` / `read-only` | `223s` | `11,503,459` (`11,212,032`) | `30,987` | `3,922` | `FAIL` — Verified **135/135** cold-start predictions across all 45 folds, zero `.joblib`/pickle imports, R03 #3, RSS provenance; flagged 4 subtle edge cases (dup stress IDs, fractional `0.5` fold, omitted manifest entries) |
| `ntl-r04-sol-review-v3` | `gpt-6.2-sol` / `high` / `read-only` | `95s` | `13,213,549` (`12,912,128`) | `34,427` | `4,157` | `FAIL` — Verified 3/4 guards (dup stress IDs, all 6 manifest omission probes, M3 resume); flagged `pd.to_numeric()` rounding `"1.0000000000000000001"` / `Decimal` to `1` |
| **`ntl-r04-sol-review-v4`** | **`gpt-6.2-sol` / `high` / `read-only`** | **`112s`** | `15,211,229` (`14,902,912`) | `38,607` | `4,522` | **`PASS`** — Pre-conversion exact-integer check passed all 14 probes, 51/51 tests passed, Lockbox sealed (`0` openings), **0 risks/blockers** |

---

## 3. Hard Acceptance Gates Summary

| Gate | Requirement | Measured Evidence | Status |
|---|---|---|---|
| **G1. Pure Official Dev Scope** | 9 models trained exclusively on 2,159 authenticated Dev rows (`120` prompts, `[432, 432, 432, 432, 431]`), 0 external data | Verified across all 45 fold digests & `validate_oof_contract` | **PASS** |
| **G2. Zero Leakage** | Fold-local vectorizers/scalers/n-grams/inner-CV temperature/class weights; no `prompt_id` features; M3 fixed final epoch | Verified by code review, 51 unit tests, and Sol `v1`–`v4` | **PASS** |
| **G3. Lockbox Seal** | Zero prospective Lockbox openings; no sentinel; R01/R02/R03/official data/shared `anti-codex` unmodified | `0` openings in 149 log entries; all protected SHA-256 hashes match byte-for-byte | **PASS** |
| **G4. Independent M3 Encoder** | Pinned Apache-2.0 `answerdotai/ModernBERT-base` (`8949b909...`, `572.96 MiB` < `2 GB`), fresh 18-class head/fold, real MPS 5-fold | Real MPS smoke (`2.01s`) + full 5-fold (`0.2982` BA / `2.0836` LogLoss) + `dryrun_repeat` (`0.0` diff) | **PASS** |
| **G5. Non-Executable Cold-Start Inference** | Zero `pickle`/`joblib` in inference; SHA-256 authenticated artifacts; strict `['id', 'text']` single-row contract | `0` `.joblib` files under `runs/NTL-R04/`; `M3` `weights_only=True`; **135/135** cold-start fold parity verified | **PASS** |
| **G6. Repeatability** | Deterministic CPU reruns + M3 reload determinism | `B03` & `M5b_byte` exact bit-identical OOF match; `M3` `dryrun_repeat` `0.0` diff | **PASS** |
| **G7. Protected Boundary Integrity** | `train.csv`, `split_assignments.csv`, `split_manifest.json`, `NTL-R02` ZIP, `NTL-R03` ZIP, shared `anti-codex` unchanged | All SHA-256 checksums verified identical to preflight | **PASS** |
| **G8. Clean Non-Sensitive ZIP** | Report ZIP contains ONLY reports + non-sensitive metrics/protocol/review summaries; 0 raw official/Lockbox text prefixes; 0 weights/checkpoints/credentials | Verified by automated leakage scan prior to delivery (recorded in `artifacts/acceptance_check.json`) | **PASS** |

---

## 4. Protected Boundary Checksums (Post-Run Verification)

- `reproduction/data/official/train.csv`: `40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`
- `research/NTL-R03/artifacts/split_assignments.csv`: `7257ae846d2b820be42028cd8ac0538860f5613e0bc1c65a705a338b4e550503`
- `research/NTL-R03/artifacts/split_manifest.json`: `4ac8e52e360e0cb3cfac2588ab8647bd38f101a1035a39420d3e3b2a1a0d3eb2`
- `research/NTL-R02/NTL-R02_reports_2026-12-07.zip`: `54ea70de8840cebf149b5a6a73a2b66871f6f27c487838b2da937ca2c6e6552b`
- `research/NTL-R03/NTL-R03_reports_2026-12-07.zip`: `f1250a1bca99cf207c28fcb3ed801f3c6d040cda427ddabbae41981d0f9f8301`
- `research/NTL-R04/protocol_config.json`: `1f0dd38238a34f75fbaed582d95e5a3ec3408665971eaecd05e29bfdf4cea63d`
