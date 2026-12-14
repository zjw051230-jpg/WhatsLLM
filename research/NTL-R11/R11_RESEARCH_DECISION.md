# NTL-R11 Research Decision Report (`PARTIAL — EARLY STOP`)

- **Experiment**: `NTL-R11` — Same-Prompt Paired Swap-Loss LoRA on `microsoft/deberta-v3-large`
- **Run Status**: **`PARTIAL_EARLY_STOP_BY_USER`** (stopped cleanly by user directive at `2026-12-13 05:54 CST` after `44 / 60` core fits completed on remote GPU 5; **ZERO** missing folds imputed or extrapolated to 900 rows)
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`
- **Cloud Spend**: `$0.00` (remote authorized GPU 5 only, `0` foreign processes disturbed, `0` remote deletions, Holdout / `train.csv` / Lockbox sealed)
- **Protocol Status**: **CLOSED — HARD STOP** (No automatic entry into R12)

---

## 1. Executive Verdict

- **Did `M+p0` beat `p0 (411)`?**: **NO** (`M_s1+p0 = 405 / 900`, `-6 hits`, `95% CI [-15, +2]`, `ΔLL = +0.007894`).
- **Did any arm reach Practical (`>= 420`, `ΔLL <= +0.02`) or Strong (`>= 423`) gates?**: **NO** (0 candidates promoted; gates are NOT lowered for partial runs).
- **Incumbent Disposition**: **RETAIN `r08_Row10_B8` (`411 / 900`, `45.67% BA`, `LL = 1.630415`) and `ref_C9` (`406 / 900`, `45.11% BA`, `LL = 1.698715`)**.
- **Scientific Verdict on Core Question**:
  1. **LoRA representation adaptation works standalone**: `L_s1 (275, LL 2.0183)` beat frozen `F_s1 (256, LL 2.2919)` by **`+19 hits` / `-0.2736 LL`** (`CI [-0.3258, -0.2174]`), and `M_s1 (269, LL 2.0287)` beat frozen `FM_s1 (253, LL 2.3102)` by **`+16 hits` / `-0.2815 LL`** (`CI [-0.3370, -0.2226]`), with true-group conditional LL dropping `-0.066` / `-0.063`. However, a single `DeBERTa-v3-large` LoRA (`~30% BA`) remains `~136–142` hits weaker than the 9-voter multi-backbone incumbent `p0 (411)`, so fixed `0.9/0.1` fusion hurts `p0` (`4 rescues / 10 losses = -6 hits`).
  2. **Same-prompt swap loss did NOT beat plain CE or cross-prompt swap**:
     - On LoRA (`900` rows, seed `20261207`): `M_s1 (269, LL 2.0287)` trailed plain CE `L_s1 (275, LL 2.0183)` by `-6 hits` (`CI [-17, +4]`) and `+0.0103 LL` (`CI [+0.0061, +0.0149]`), reducing true-group conditional LL slightly (`1.6027` vs `1.6068`) at the cost of `+13` cross-group errors (`168` vs `155`).
     - On Frozen (`900` rows, 2-seed): `FM_2seed (260, LL 2.3062)` lost strictly to `F_2seed (270, LL 2.2880)` by `-10 hits` (`CI [-19, -2]`) and `+0.0181 LL` (`CI [+0.0153, +0.0209]`).
     - **Key Counterexample (`PARTIAL` 4-fold `720`-row diagnostic, Folds `0–3`)**: Cross-prompt control **`X_s1 (217 / 720, LL 2.0383)` outperformed same-prompt `M_s1 (212 / 720, LL 2.0455)` by `+5 hits` and `-0.0072 LL`** (and beat `L_s1 = 215 / 720` by `+2 hits`), with all three tied at `316 / 720` when fused with `p0` (`324 / 720`). Per §7, because `X >= M`, **same-prompt alignment is NOT supported**.
  3. **296-D PCA compression (`F` vs `C296`)**: `F_2seed (270, LL 2.2880)` vs `C296_2seed (272, LL 2.2859)` (`-2 hits`, `CI [-11, +8]`) shows no 296-D readout bottleneck on frozen DeBERTa features.

---

## 2. Complete 5-Fold (`900`-Row) Master Table

| System | Hits / 900 | `BA_18` | `LL` (FP64) | True-Group Cond LL | Same-Vendor / Same-Grp-XVendor / Cross-Grp Err | Rescues / Losses / W→W / Unchanged (vs `p0`) | `ΔHits` vs `p0` | `ΔLL` vs `p0` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`p0` (`r08_Row10_B8`)** | **411** | **45.67%** | **1.630415** | **1.366808** | 281 / 144 / 64 | 0 / 0 / 0 / 900 | `0` | `0.000000` |
| `C296_2seed` / `+p0` | 272 / 411 | 30.22 / 45.67% | 2.2859 / 1.6588 | 1.6710 / 1.3807 | 288/158/182 · 281/145/63 | 6 / 6 / 8 / 880 (`+p0`) | `-139 / 0` | `+0.655 / +0.028` |
| `F_2seed` / `+p0` | 270 / 410 | 30.00 / 45.56% | 2.2880 / 1.6588 | 1.6708 / 1.3807 | 292/155/183 · 282/144/64 | 5 / 6 / 9 / 880 (`+p0`) | `-141 / -1` | `+0.658 / +0.028` |
| `FM_2seed` / `+p0` | 260 / 410 | 28.89 / 45.56% | 2.3062 / 1.6592 | 1.6637 / 1.3804 | 284/154/202 · 282/143/65 | 5 / 6 / 11 / 878 (`+p0`) | `-151 / -1` | `+0.676 / +0.029` |
| **`L_s1` (LoRA+CE)** | 275 | 30.56% | 2.018317 | 1.606848 | 290 / 180 / 155 | 77 / 213 / 240 / 370 | `-136` | `+0.387902` |
| **`L_s1+p0`** | 405 | 45.00% | 1.637601 | 1.374208 | 282 / 146 / 67 | **4 / 10 / 26 / 860** | **`-6`** | `+0.007186` |
| **`M_s1` (LoRA+Swap)** | 269 | 29.89% | 2.028663 | 1.602688 | 280 / 183 / 168 | 73 / 215 / 245 / 367 | `-142` | `+0.398248` |
| **`M_s1+p0` (Primary s1)** | 405 | 45.00% | 1.638309 | 1.373425 | 282 / 147 / 66 | **4 / 10 / 26 / 860** | **`-6`** | `+0.007894` |

### Matched 4-Fold (`720`-Row, Folds `0–3`) Diagnostic (`PARTIAL` — Never Extrapolated to `900`)

| System (`seed=20261207`, Folds `0,1,2,3`, `720` rows) | Standalone Hits / 720 (`LL`) | `+p0` Hits / 720 (`LL`) |
|---|---:|---:|
| `p0` (4-fold slice) | — | **324** (`1.655232`) |
| `L_s1` (LoRA + CE) | 215 (`2.033961`) | 316 (`1.662427`) |
| `M_s1` (LoRA + Same-Prompt Swap) | 212 (`2.045452`) | 316 (`1.663442`) |
| **`X_s1` (LoRA + Cross-Prompt Swap)** | **217** (`2.038272`) | 316 (`1.663168`) |

---

## 3. Uncompleted Scope & Non-Binding Next Recommendations (NO AUTO-ENTRY)

- **Uncompleted due to User Early Stop**: `X_s1` Fold 4, `L_s2`, `M_s2`, `X_s2`, and optional branches `P` (R10-P02 on LoRA features), `N` (true-nested calibration), and `SC` (supervised contrastive).
- **Audit Scope Note**: Per §0, independent recalculation was performed by a fresh read-only `GPT-6 Luna Max` thread (same model family as implementer; limitation explicitly noted in `LUNA_INDEPENDENT_REVIEW.md`).
- **Non-Binding Next Suggestions**:
  1. Do NOT continue same-prompt swap loss on `DeBERTa-v3-large` (`M` trailed both `L` and `X`).
  2. If representation specialization is pursued in a future approved round, target stronger causal/long-context backbones (e.g., `qwen3-8b-base` / `qwen3-14b-base` already cached remotely, `>512` tokens) rather than 512-token encoder-only DeBERTa, or proceed to R12 true conditional likelihood once authorized generator weights / new user data are ready.
