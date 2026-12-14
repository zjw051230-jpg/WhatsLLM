# NTL-R04 — LLM Fingerprint, Complementarity & Stress Analysis

This report synthesizes what actually distinguishes the 18 LLMs on **pure official 120-prompt Dev** (`2,159` rows) without external data, prompt leakage, or post-hoc test adaptation. All findings derive from `research/NTL-R04/artifacts/{r04_summary,bootstrap_pairs,error_analysis,stress_eval}.json` and `per_class_recall.csv`.

---

## 1. Core Discovery: Strong Cross-Family Orthogonality

Even though `B03` (`0.3232` BA), `M3` (`0.2982` BA), and `M5b_byte` (`0.2394` BA) are modest individual first-round baselines trained on only `~1,727` rows/fold (`~96` examples per class per fold), their errors are remarkably uncorrelated:

| Model Pair | Prediction Disagreement Rate | Oracle Union BA | Only `A` Correct | Only `B` Correct | Both Correct | Both Wrong |
|---|---:|---:|---:|---:|---:|---:|
| **`B03` vs `M3`** | **`67.99%`** | **`0.4663`** | `363` | `309` | `335` | `1,152` |
| **`B03` vs `M5b_byte`** | **`78.42%`** | **`0.4579`** | `472` | `291` | `226` | `1,170` |
| `B03` vs `M5b_char` | `76.38%` | `0.4552` | `450` | `285` | `248` | `1,176` |
| `M5b_byte` vs `M3` | `78.05%` | `0.4394` | `305` | `432` | `212` | `1,210` |
| `M5b_char` vs `M3` | `77.44%` | `0.4408` | `308` | `419` | `225` | `1,207` |
| `M5b_byte` vs `M5b_char` | `23.34%` | `0.2815` | `75` | `91` | `442` | `1,551` |

**Why this matters**: Combining just one representative from each distinct family (`1/3 B03 + 1/3 M5b_byte + 1/3 M3`, zero tuned weights) lifts Balanced Accuracy by **`+4.08pp`** (`0.3232 → 0.3639`, 95% CI `[+2.50pp, +5.65pp]`) and slashes LogLoss from `2.0836` (`M3`) / `2.2670` (`B03`) down to **`1.8465`**. In contrast, `M5b_byte` and `M5b_char` share `76.7%` prediction agreement and only raise Oracle BA to `0.2815`, confirming that **true architectural diversity (Sparse × Generative × Dense) beats intra-family tweaking**.

---

## 2. Per-Class Fingerprint Specialization Across Families

Different model families excel on completely different target LLMs (denominators: `120` rows/class, except `claude-fable-5` with `119`):

| Target Class | `B03` | `M5b_byte` | `M5b_char` | `M3` | Equal Blend | Dominant Signal / Pattern |
|---|---:|---:|---:|---:|---:|---|
| `gemini-3.1-pro-preview` | `0.617` | `0.300` | `0.400` | `0.592` | **`0.667`** | Strong lexical + dense signature |
| `claude-opus-5` | `0.450` | `0.350` | `0.367` | **`0.533`** | **`0.625`** | **Dense encoder leads**; huge 3-family synergy (`+9.2pp` over best single) |
| `gpt-6-astra` | `0.467` | `0.375` | `0.392` | **`0.500`** | **`0.567`** | All 3 families strong; blend adds `+6.7pp` |
| `claude-opus-4-6` | **`0.450`** | `0.100` | `0.150` | `0.358` | **`0.517`** | Sparse + dense synergy (`+6.7pp`) |
| `qwen3.8-max` | **`0.467`** | `0.158` | `0.175` | `0.383` | **`0.508`** | Distinctive sparse lexical/cross-tokenizer fingerprint |
| `gemini-3.7-flash` | `0.317` | **`0.733`** | `0.633` | `0.325` | `0.467` | **Generative n-gram sink** (see Section 3) |
| `claude-sonnet-5` | **`0.417`** | `0.392` | `0.350` | `0.258` | **`0.425`** | Sparse + generative lead over dense |
| `claude-opus-4-8` | `0.308` | **`0.358`** | `0.283` | `0.325` | **`0.417`** | Balanced 3-way gain (`+5.9pp`) |
| `gemini-3.6-flash` | **`0.325`** | `0.200` | `0.275` | `0.317` | **`0.358`** | Sibling confusion with `3.7`/`3.8`/`3.1-pro` |
| `gpt-5.5` | **`0.383`** | `0.050` | `0.092` | `0.325` | `0.358` | Hurt in blend by `M5b_byte` prior bias |
| `kimi-k3` | `0.233` | `0.150` | `0.200` | **`0.350`** | **`0.350`** | **Dense encoder leads by `+11.7pp` over `B03`** |
| `gemini-3.8-flash` | **`0.300`** | `0.108` | `0.150` | `0.292` | `0.300` | Heavy symmetric confusion with `gemini-3.7-flash` |
| `gpt-5.6-luna` | `0.167` | **`0.375`** | `0.350` | `0.200` | `0.233` | **Generative LM beats sparse & dense** |
| `glm-5.3-flash` | **`0.208`** | `0.150` | `0.167` | `0.092` | `0.200` | Hard sibling bottleneck (`zai`) |
| `gpt-5.6-sol` | `0.208` | **`0.308`** | `0.258` | `0.108` | `0.158` | **Generative LM leads**; severe `gpt-5.6` sibling overlap |
| `gpt-5.6-terra` | **`0.233`** | `0.100` | `0.100` | `0.142` | `0.150` | Hardest `gpt-5.6` sibling |
| `glm-5.3` | **`0.150`** | `0.075` | `0.075` | `0.092` | `0.133` | Hard sibling bottleneck (`zai`) |
| `claude-fable-5` | `0.118` | `0.025` | `0.025` | **`0.176`** | `0.118` | Hardest single class across all families |

---

## 3. Error Structure & Generative Class-Entropy Sink Diagnosis

### 3.1 Within-Family vs. Between-Family Errors
Roughly **half of all errors occur between sibling models of the same vendor family** (whereas random guessing across 18 classes would only land within-family ~18% of the time):

| Model | Within-Family Share of Errors | Between-Family Share of Errors | Within-Family BA (`anthropic` / `google` / `openai` / `zai`) |
|---|---:|---:|---|
| `B01` | `51.0%` | `49.0%` | `0.320 / 0.433 / 0.273 / 0.121` |
| `B02` | `47.5%` | `52.5%` | `0.347 / 0.381 / 0.267 / 0.163` |
| `B03` | `49.2%` | `50.8%` | `0.349 / 0.390 / 0.292 / 0.179` |
| `M5b_byte` | `54.8%` | `45.2%` | `0.245 / 0.335 / 0.242 / 0.112` |
| `M5b_char` | `54.9%` | `45.1%` | `0.235 / 0.365 / 0.238 / 0.121` |
| `M3` | `51.0%` | `49.0%` | `0.330 / 0.381 / 0.255 / 0.092` |

Top confusion pairs confirm four concrete sibling bottlenecks for R05:
1. **Gemini Flash cluster** (`gemini-3.7-flash` ↔ `gemini-3.8-flash` ↔ `gemini-3.6-flash`): top confusion in BOTH `B03` (`35` + `31` errors) and `M3` (`42` + `35` errors).
2. **`zai` cluster** (`glm-5.3` ↔ `glm-5.3-flash`): within-family BA is only `0.092–0.179` across all models (`23+22` errors in `B03`; `25` in `M3`).
3. **`gpt-5.6` trio** (`luna` / `sol` / `terra` + `gpt-5.5`): `31` `terra→luna` errors in `M3`, `22` `terra→gpt-5.5` in `B03`.
4. **`claude-fable-5`**: lowest recall across every model (`0.025–0.176`), frequently absorbed by sibling Claude models.

### 3.2 Key Scientific Finding on `M5b`: Per-Class Perplexity Sink Bias
Inspecting `M5b_byte`'s confusion matrix reveals a striking mechanism: its top 3 off-diagonal errors are **`gemini-3.6-flash → gemini-3.7-flash` (77)**, **`gemini-3.8-flash → gemini-3.7-flash` (76)**, and **`gemini-3.1-pro-preview → gemini-3.7-flash` (59)**!
- **Mechanism**: Pure generative class LMs score `log P(text | class)` without normalizing for each class LM's baseline cross-entropy on generic English. A class whose training corpus has smoother/broader n-gram coverage (`gemini-3.7-flash`, `claude-sonnet-5`, `gpt-5.6-luna`) acts as an **attractor/sink**, inflating its recall (`0.733`) while starving sibling classes (`gemini-3.8-flash` `0.108`, `gpt-5.5` `0.050`).
- **Actionable R05 Fix**: Single-scalar temperature `T` cannot remove per-class log-likelihood offsets `b_c`. Adding **fold-internal class-wise bias/intercept calibration** (or feeding the 18 raw log-likelihoods into an outer-fold-isolated discriminative meta-learner in M6) should eliminate this sink bias and dramatically raise `M5b`'s standalone BA and ensemble contribution.

---

## 4. Length-Bucket & Shift Stress Diagnostics (Read-Only Frozen OOF)

Evaluating frozen OOF predictions across word-count buckets (`short ≤70`, `middle 71–130`, `long >130` words; zero refitting):

| Model | Short (`≤70` w) BA | Middle (`71–130` w) BA | Long (`>130` w) BA | Long − Short Gap |
|---|---:|---:|---:|---:|
| `B01` | `0.2545` | `0.3055` | `0.3322` | `7.77pp` |
| `B02_no_raw_length` | `0.2392` | `0.2806` | `0.3416` | `10.24pp` |
| `B02` | `0.2454` | `0.3001` | `0.3605` | `11.51pp` |
| `B03_no_xrtok` | `0.2575` | `0.3085` | `0.3659` | `10.84pp` |
| **`B03`** | **`0.2712`** | **`0.3166`** | **`0.3664`** | `9.52pp` |
| `M5b_byte` | `0.2153` | `0.2358` | `0.2564` | **`4.11pp`** (most length-stable) |
| `M5b_char` | `0.2144` | `0.2464` | `0.2614` | **`4.70pp`** |
| `M3` | `0.2418` | `0.2849` | `0.3491` | `10.73pp` |

**Three stress takeaways**:
1. **Cross-tokenizer features (`B03` vs `B03_no_xrtok`) pay off specifically on short texts**: `+1.37pp` on `≤70` words (`0.2712` vs `0.2575`), `+0.81pp` on `71–130` words, and `+0.05pp` on `>130` words — shrinking `B03`'s short-text vulnerability!
2. **Raw length (`B02` vs `B02_no_raw_length`)** adds `+1.51pp` BA on Dev (especially in the middle/long buckets), **but worsens LogLoss (`2.2672` vs `2.2012`)**, signaling over-confident length shortcuts that must be monitored under hidden-test length shift.
3. **`M5b` generative LMs exhibit the smallest degradation on short passages (`4.1–4.7pp` drop vs `9.5–11.5pp` for sparse/dense)** because per-unit normalized likelihood does not depend on document length or bag-of-words sparsity.
