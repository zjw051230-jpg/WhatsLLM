# NTL-R05A — External Data Licensing, OpenRouter Availability & R05B Feasibility (Read-Only)

- **Audit Scope**: Strictly read-only, zero spending, zero API keys, zero live generation calls, zero external data admitted (`admit = 0` preserved from NTL-R03; frozen R03 manifest untouched).
- **Access Date**: `2026-12-08` (Asia/Shanghai)
- **Live Public Catalog Snapshot**: `research/NTL-R05A/artifacts/openrouter_catalog_check.json` (`https://openrouter.ai/api/v1/models`, `470` public models, unauthenticated GET)

---

## 1. Deep Audit of Top 3 Traceable `unresolved` R03 Sources (All 18 Classes Covered)

From R03's frozen inventory (`24` source units, `68,642` rows, `admit=0 / exclude=7 / unresolved=17`, `12,339` quarantined hashes), **exactly three `unresolved` source units cover all 18 canonical labels**. None is recommended for automatic admission; all three remain `unresolved` pending legal & provenance resolution:

| Field | Candidate 1: `ntl_18model_corpus` | Candidate 2: `passages_clean:new` | Candidate 3: `dahal_pool_v1:prvsiyan` |
|---|---|---|---|
| **Local Path (R03)** | `reproduction/data/n02-fast-smoke/ntl-18-model-corpus/ntl_18model_passages.parquet` | `downloads/.../rohanexploit-kaggle-name-that-llm-top20/data/ref_dataset/passages_clean.csv` (`split=new`) | `reproduction/data/dahal/pool_v1.parquet` (`source=prvsiyan`) |
| **Rows / Remaining after R03 Gate** | `20,503` / `19,904` (`599` quarantined) | `4,158` / `3,708` (`450` quarantined) | `4,257` / `3,839` (`872` quarantined) |
| **Prompts / Class Balance** | `3,638` prompts; **severe 11× skew** (`claude_5models`: `3,338` prompts / `16,603` rows vs `other_13models`: `300` prompts / `3,900` rows; **zero cross-block prompt overlap**) | `231` balanced 18-model prompt groups (`231` rows/class) | `269` prompts; **3,759 rows overlap `passages_clean:new`** |
| **Publisher & Source Traceability** | Local README (`ntl-18-model-corpus/README.md`) cites Anthropic Messages API (`2026-11-02`) + OpenRouter (`2026-11-02`) | `rohanexploit-kaggle-name-that-llm-top20` GitHub repo (derived from public Kaggle ref dataset); rich row-level telemetry (`requested_model_id`, `served_model_id`, `provider_route`, `cost_usd`, `reasoning_tokens`) | Aggregated in Nishant Dahal `pool_v1.parquet` (`source=prvsiyan`); **lacks row-level `served_model_id` / `provider_route` columns** |
| **Declared Dataset License** | **CC BY 4.0** (README explicitly adds: *"Respect the providers' terms of use"*) | Repo/dataset lacks unified row-level upstream clearance | Aggregated third-party pool; no unified upstream clearance |
| **Critical Provenance / Contamination Findings** | `7.3%` HTTP 400/reasoning-only failure rate in Claude block; narrow word length (`p10=97`, `p90=110`), `3.3%` newline rate; no `served_model_id` column | **NEW R05A FINDING**: `provider_route` metadata reveals **`562 / 4,158` rows (`13.5%`) were routed via `kaggle_proxy`** even inside `split=new` (not only `proxy_v1`)! `requested_model_id == served_model_id` on all rows; `gpt-5.5` served as `gpt-5.5-2026-04-23`, `qwen3.8-max` as `qwen/qwen3.8-max-0902`; `2.7%` Markdown | Absorbs **`498` hidden `proxy_v1` rows** (quarantined by R03) AND overlaps `3,759` rows of `passages_clean:new` (including its `kaggle_proxy` rows) |
| **Overlap Risk** | `266` direct official near-dup hits + `333` linked (`599` total quarantined) | `53` direct + `397` linked official hits (`450` total quarantined) | `51` direct + `367` linked official hits + `498` Benchmark copies (`872` total quarantined) |
| **R05A Disposition** | **`UNRESOLVED` (DO NOT ADMIT)** | **`UNRESOLVED` (DO NOT ADMIT; `kaggle_proxy` subset requires explicit rule check)** | **`UNRESOLVED` (REDUNDANT WITH CANDIDATE 2 & LOWER TELEMETRY)** |

---

## 2. Competition Rules vs. Upstream Provider Terms (Separated Legal Assessment)

Public web searches conducted on `2026-12-08` (without logging into Kaggle or making any paid API requests) establish a sharp distinction between **Kaggle competition rules** and **upstream model provider Terms of Use**:

1. **Kaggle Competition Rules (`kaggle.com/competitions/name-that-llm`)**:
   - External datasets and pre-generated synthetic API passages are permitted under Kaggle's public external-data rules **only if freely and publicly available to all competitors** (e.g., published as a public Kaggle Dataset prior to deadline; privately held generated data cannot be used) and **no live API calls occur during offline scoring**.
   - **Blocking Gap**: Exact verbatim full text of the competition's official Rules page and host forum rulings (e.g., Discussion #752084 regarding `kaggle_proxy` / Benchmarks free quota and synthetic data) still requires direct authenticated/verbatim verification by the human Controller before any external dataset is admitted.
2. **Upstream Model Provider Terms (Cannot Be Waived by Third-Party Dataset CC BY 4.0 or OpenRouter Proxy)**:
   - **Anthropic (Claude)**: Commercial Terms / AUP prohibit training *competing general-purpose LLMs*, but Anthropic's published guidance explicitly permits using outputs for narrow, non-competing downstream **classifiers** (categorization, sentiment, anomaly detection). *(Still requires confirming exact applicable API agreement for `claude-fable-5`, `claude-opus-4-6/4-8/5`, `claude-sonnet-5`.)*
   - **OpenAI (GPT)**: Terms of Use prohibit using Output *"to develop artificial intelligence models that compete with OpenAI's products and services"*. Whether a narrow 18-class authorship attribution classifier triggers anti-distillation / competitive-model clauses remains a **legal grey area requiring human/Controller sign-off**.
   - **Google (Gemini)**: Generative AI Additional Terms prohibit using Outputs to *"create or improve models similar to a Google Model"* or develop competing models (exceptions apply only to official platform fine-tuning/distillation). Narrow authorship classification is not a substitute LLM, but lacks explicit carve-out wording comparable to Anthropic's classifier guidance → **UNVERIFIED**.
   - **Zhipu AI (Z.ai / GLM), Moonshot AI (Kimi), Alibaba Cloud (Qwen Model Studio)**: Developer API terms separate consumer chat from API usage (API inputs/outputs are not trained on by providers), and anti-distillation clauses target competing commercial foundation models; however, explicit written permission to redistribute generated passages publicly (as required by Kaggle's public external-data disclosure rule!) is **UNVERIFIED** across all 6 providers.
   - **Critical Conflict to Highlight for Controller**: Even if a provider permits *internal* classifier training on API outputs, **Kaggle's external-data rule requires publishing any newly generated dataset publicly**, which may conflict with provider output-redistribution or dataset-sharing clauses. Therefore, **no admission recommendation is issued in R05A**; all external sources remain `unresolved` (`admit = 0`).

---

## 3. Live Unauthenticated OpenRouter Public Catalog Check (`2026-12-08`, 470 Models)

All **18 / 18** target models map to active public endpoints on OpenRouter (`https://openrouter.ai/api/v1/models`), with three crucial operational caveats:
1. **Dot-vs-Hyphen Slug Mapping**: `claude-opus-4-6` → `anthropic/claude-opus-4.6` and `claude-opus-4-8` → `anthropic/claude-opus-4.8`.
2. **Snapshot Pinning / Drift Risk**: `qwen3.8-max` matches dated snapshot `qwen/qwen3.8-max-0902` (matching `passages_clean:new` telemetry; `qwen/qwen3.8-max-prime` is a distinct newer variant and must NOT be mixed). Conversely, `openai/gpt-5.5` has **no date-pinned snapshot** on OpenRouter (whereas `passages_clean:new` logged `gpt-5.5-2026-04-23`), creating potential silent snapshot drift.
3. **Hidden Reasoning Tokens Dominate Cost (~88% of Billed Output Tokens)**: Across `passages_clean:new`'s 4,158 real rows, visible passages average ~130–160 words (~170 tokens), **but billed `output_tokens` average `1,350.9` due to `1,183.5` mean reasoning tokens** (led by `gemini-3.1-pro-preview` `3,499`, `gemini-3.6-flash` `2,716`, `gemini-3.8-flash` `2,712`, `qwen3.8-max` `2,205`, `glm-5.3-flash` `2,156`, `kimi-k3` `2,060`).

| Canonical Target | OpenRouter Public Slug (`2026-12-08`) | Match Status | Input \$/1M | Output \$/1M | `:batch`? | Emp. Mean Out (Reas.) Tok | Est. \$/Call |
|---|---|---|---:|---:|:---:|---:|---:|
| `claude-fable-5` | `anthropic/claude-fable-5` | `EXACT` | `10.00` | `50.00` | No | `287` (`52`) | `$0.01516` |
| `claude-opus-4-6` | `anthropic/claude-opus-4.6` | `DOT_ALIAS_EXACT` | `5.00` | `25.00` | Yes | `167` (`0`) | `$0.00457` |
| `claude-opus-4-8` | `anthropic/claude-opus-4.8` | `DOT_ALIAS_EXACT` | `5.00` | `25.00` | Yes | `222` (`0`) | `$0.00595` |
| `claude-opus-5` | `anthropic/claude-opus-5` | `EXACT` | `5.00` | `25.00` | Yes | `399` (`172`) | `$0.01038` |
| `claude-sonnet-5` | `anthropic/claude-sonnet-5` | `EXACT` | `2.00` | `10.00` | No | `244` (`1`) | `$0.00260` |
| `gemini-3.1-pro-preview` | `google/gemini-3.1-pro-preview` | `EXACT` | `2.00` | `12.00` | No | `3,638` (`3,499`) | `$0.04382` |
| `gemini-3.6-flash` | `google/gemini-3.6-flash` | `EXACT` | `0.75` | `3.75` | No | `2,844` (`2,716`) | `$0.01073` |
| `gemini-3.7-flash` | `google/gemini-3.7-flash` | `EXACT` | `0.75` | `3.75` | No | `2,265` (`2,130`) | `$0.00855` |
| `gemini-3.8-flash` | `google/gemini-3.8-flash` | `EXACT` | `0.825` | `4.125` | No | `2,853` (`2,712`) | `$0.01183` |
| `glm-5.3` | `z-ai/glm-5.3` | `EXACT` | `0.070` | `1.40` | No | `2,153` (`2,005`) | `$0.00302` |
| `glm-5.3-flash` | `z-ai/glm-5.3-flash` | `EXACT` | `0.036` | `0.078` | No | `2,303` (`2,156`) | `$0.00018` |
| `gpt-5.5` | `openai/gpt-5.5` | `NO_DATE_PIN` | `5.00` | `30.00` | No | `308` (`146`) | `$0.00965` |
| `gpt-5.6-luna` | `openai/gpt-5.6-luna` | `EXACT` | `0.20` | `1.20` | No | `698` (`545`) | `$0.00085` |
| `gpt-5.6-sol` | `openai/gpt-5.6-sol` | `EXACT` | `5.00` | `30.00` | No | `593` (`441`) | `$0.01819` |
| `gpt-5.6-terra` | `openai/gpt-5.6-terra` | `EXACT` | `2.00` | `12.00` | No | `456` (`305`) | `$0.00563` |
| `gpt-6-astra` | `openai/gpt-6-astra` | `EXACT` | `10.00` | `50.00` | No | `311` (`159`) | `$0.01637` |
| `kimi-k3` | `moonshotai/kimi-k3` | `EXACT` | `0.192` | `15.90` | No | `2,228` (`2,060`) | `$0.03544` |
| `qwen3.8-max` | `qwen/qwen3.8-max-0902` | `DATED_SNAPSHOT` | `2.00` | `6.00` | Yes | `2,349` (`2,205`) | `$0.01430` |
| **Total (18-model prompt group)** | — | **18 / 18 active** | — | — | 4 `:batch` | `24,316` out tok | **\$0.21723** |

- **Budget Range (Live `2026-12-08` OpenRouter, Including 10–20% Failure/Retry/Filter Overhead)**:
  - **Pilot (`50` balanced prompt groups = `900` passages)**: **\$11.95 – \$13.03**
  - **Small Scaling Test (`200` prompt groups = `3,600` passages)**: **\$47.79 – \$52.14**
  - **Medium Scaling Test (`500` prompt groups = `9,000` passages)**: **\$119.48 – \$130.34**
  - *(Note: `:batch` endpoints on `claude-opus-4.6/4.8/5` and `qwen3.8-max-0902` can save ~\$0.016/group ≈ 7.4%; capping optional reasoning effort is NOT advised unless verified against official `train.csv` regime, as R03 excluded `pilot:low` for regime mismatch.)*

---

## 4. R05B Small-Scale Data Collection Design (Design Only — Zero Execution)

If and only if the Controller clears both (a) Kaggle official Rules & public-sharing compliance and (b) upstream provider ToS / budget authorization:

1. **Balanced Prompt-Paired Matrix**: Author `N` completely original prompts stratified across `10+` domains, `4` task styles (expository, argumentative, technical explanation, narrative/synthesis), and `3` target length regimes (`50–70`, `90–120`, `140–200` words) — sending **every prompt to all 18 models** so topic and model label are strictly orthogonal (no `ntl_18model_corpus`-style 11× block skew).
2. **Strict Provenance & Quality Gates (Reject-on-Fail)**:
   - Log exact `requested_model_id`, `served_model_id`, `provider_route`, `finish_reason`, `input_tokens`, `output_tokens`, `reasoning_tokens`, `utc_timestamp`, and HTTP status per call; **disable OpenRouter automatic provider/model fallback (`allow_fallbacks: false`)**.
   - Reject and quarantine any row with missing/unmapped label, `served_model_id != requested_model_id`, refusal/truncation, exact/near-duplicate against official `train.csv` (R03 one-way cosine `>= 0.30` gate), or severe regime drift (excessive Markdown/bullets vs official prose).
3. **Evaluation Discipline & Fixed Scaling Ablation**:
   - Reserve `20%` of newly generated prompts as a **truly unseen fresh-prompt validation set** (never treating historical Lockbox as a fresh blind test), while evaluating on the frozen 120-prompt Dev 5-fold CV (adding external groups strictly inside outer `train_fold`s only!).
   - Run a pre-registered learning curve (`+0`, `+50`, `+150`, `+300` clean 18-model prompt groups) on **the exact same ModernBERT-base + B03 + A1-TB stack** before spending compute on 8B–14B backbones.

---

## 5. Preliminary 8×L40 Resource Plan (Design Only — Unverified Remote Specs, Zero Connection)

> **Explicit Caveat**: Remote 8×L40 hardware specs, VRAM (assumed 48 GB/GPU GDDR6), NVLink/PCIe topology, storage, and connectivity are **UNVERIFIED**; zero SSH/network probes were attempted, and separate Controller authorization is required before any remote connection.

- **Stage 1 (Data-vs-Compute First)**: Measure `+N` clean prompt-group scaling on lightweight encoders (`ModernBERT-base`, `DeBERTa-v3-large`) using 8×L40 purely for **embarrassingly parallel fold/seed execution** (5 folds simultaneously on 5 GPUs → ~10–15 min wall time per 5-fold experiment vs ~55 min sequential on M3 Max MPS!).
- **Stage 2 (Larger Backbones / LoRA Only After Data Scaling Proven)**: Train 2–3 architecturally diverse 3B–8B open-weight LoRA/sequence classifiers (bf16 + gradient checkpointing, ~18–26 GB VRAM/GPU on 48 GB L40) + optional `M5a` causal-LM perplexity feature extraction (1.5B–4B Apache-2.0 causal LMs).
- **Kaggle 9h Offline Inference Budget Constraint**: Keep the final ensemble strictly within Kaggle dual-T4 / P100 9-hour offline runtime (~4,000 test rows): target `<= 3` medium/large neural models (`fp16` batched inference ~20–40 min total) + `B03` sparse (`< 1 min`) + `A1-TB` calibrated n-gram (`< 2 min`) + lightweight M6 meta-calibrator (`< 1 min`), reserving `> 60%` wall-time safety margin.
