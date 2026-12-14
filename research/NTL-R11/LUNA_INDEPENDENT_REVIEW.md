# Independent Read-Only Raw-OOF Audit (`LUNA_INDEPENDENT_REVIEW.md`)

- **Experiment**: `NTL-R11` (`PARTIAL_EARLY_STOP_BY_USER`)
- **Auditor**: Fresh independent read-only `GPT-6 Luna Max` thread (`01a26c44-b86a-7c62-abe5-203dc7c0bab8`, `sandbox=read-only`, `ntl-r11-luna-independent-audit` v1 → v2)
- **Method**: Direct recalculation from raw `runs/NTL-R11/*/predictions.npz` (`allow_pickle=False`) and `runs/NTL-R10/run-003/oof/r08_Row10_B8/seed-20261207/fold-*.parquet` using only NumPy, pandas, and PyArrow — **without importing `whatsllm.experiments.r11.evaluate`**
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`

---

## 1. Final Verdict

**`PASS — HIGH=0 · MEDIUM=1 · LOW=1`**

- **HIGH (`0`)**: None. All raw-OOF metrics, fusions, switches, bootstrap CIs, 4-fold diagnostics, and source serialization checks passed.
- **MEDIUM (`1` — Protocol Disclosure per §0)**: This independent audit used a fresh read-only `GPT-6 Luna Max` thread from the same GPT-6 model family as the implementer; while raw-OOF recalculation was performed completely independently without importing the main evaluator, correlated reasoning errors remain a structural limitation and are explicitly recorded here.
- **LOW (`1`)**: Five ancillary tabular/summary files (`PREFLIGHT_SUMMARY.md`, `per_fold.csv`, `switches.csv`, `paired_bootstrap.csv`, `per_class.csv`) do not repeat inline `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED` columns/headers (while `EXPERIMENT_REGISTRY.json`, `metrics.csv`, `partial_4fold_x_diagnostic.json`, `R11_RESEARCH_DECISION.md`, `CANDIDATES.json`, `mechanism_ablation.json`, `aggregate_confusion.json`, ledgers, and all `44` manifests carry both tags).

---

## 2. Independent Verification Summary

| Check | Scope | Result | Max Abs FP64 Discrepancy |
|---|---|---|---|
| **Manifest & NPZ Integrity** | `44 / 44` completed runs (`C296/F/FM` 5×2, `L/M` 5×1, `X` 4×1) | **PASS** (all registry & prediction SHA-256, shapes, finite arrays, fold metadata) | `1.554e-15` (stored prob vs `softmax(logits)`) |
| **5-Fold Arm Split Integrity** | `8 / 8` complete 5-fold arms (`900` unique IDs, `5×180`, `18×50`, `50×18`) | **PASS** (zero prompt split across folds) | `0` |
| **Partial `X` 4-Fold Integrity** | `720` unique IDs (Folds `0–3`), aligned to `L_s1` & `M_s1` | **PASS** (strictly isolated, never extrapolated to `900`) | `0` |
| **`p0` Anchor Replay & `q=p0` Identity** | `r08_Row10_B8` (`411`, `LL = 1.6304149365639864`) | **PASS** | `2.220e-16` (`p0` LL) · `5.551e-16` (`q=p0` fusion) |
| **`metrics.csv` Recalculation** | `23 / 23` rows (`p0`, `11` standalone, `11` fused: hits, `BA_18`, macro-F1, LL, true-group cond LL, 3-tier errors) | **PASS** | **`4.441e-16`** |
| **`switches.csv` Recalculation** | `23 / 23` rows (rescues, losses, wrong-to-wrong, unchanged, switched/unchanged/total LL deltas) | **PASS** | **`5.551e-16`** |
| **`partial_4fold_x_diagnostic.json`** | `13 / 13` rows (`p0`, `6` standalone, `6` fused on `720` rows) | **PASS** | `4.444e-7` (6-decimal JSON display rounding) |
| **`paired_bootstrap.csv` (`PCG64(20261207)`)** | All `8` requested contrasts (incl. `M_s1+p0 vs p0`, `L_s1+p0 vs p0`, interaction `(M_s1-L_s1)-(FM_s1-F_s1)`, `p0 vs p0 == 0`) | **PASS** (draw SHA-256 `e55537e1...` matched) | **`1.839e-16`** |
| **Source Serialization & Privacy Scan** | `7 / 7` `src/whatsllm/experiments/r11/*.py` + `19` deliverables | **PASS** (`0` executable `pickle`/`joblib`; `allow_pickle=False`; `0` username/IP/secret leaks) | `0` violations |
