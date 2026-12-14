# NTL-R04 → NTL-R05 Handoff & Controller Decision Brief

**Status**: NTL-R04 is complete and **STOPPED** awaiting Controller review. Do NOT enter R05 automatically.

---

## 1. Confirmed Starting Position Entering R05

We now possess a clean, leak-free, independently audited pure-official benchmark on the frozen 120-prompt Dev split (`2,159` rows) spanning three genuinely orthogonal model families:

- **Sparse Discriminative (`B03`)**: `0.3232` BA / `2.2670` LogLoss (strongest single-model BA)
- **Dense Neural Encoder (`M3`, ModernBERT-base on MPS)**: `0.2982` BA / **`2.0836` LogLoss** (strongest single-model probabilistic calibration)
- **Generative N-Gram LM (`M5b_byte` / `M5b_char`)**: `0.2394` / `0.2468` BA / `2.2768` / `2.2491` LogLoss (most length-invariant family)
- **Untuned 3-Family Equal Blend (`EXPLORATORY_EQUAL_WEIGHT_NOT_M6`)**: **`0.3639` BA / `1.8465` LogLoss** (`+4.08pp` over `B03`, 95% CI `[+2.50pp, +5.65pp]`; pairwise Oracle Union BA `0.458–0.466`).

---

## 2. Highest-ROI Research Priorities for R05 (Evidence-Driven)

### Priority 1 — Generative Bias Debiasing & First-Round Out-of-Fold Calibration / Stacking (`M6`)
- **Why**: R04 proved that `M5b_byte` suffers from a severe **class-entropy sink bias** (e.g., `212` Gemini sibling errors funneling into `gemini-3.7-flash`), while `B03` and `M3` have mismatched logit sharpness (`LogLoss 2.267` vs `2.084`).
- **Proposal**: Fit **fold-internal** per-class bias/temperature calibration (`log_softmax(z / T + b)` or regularized nested-CV multinomial meta-learner) strictly inside each outer `train_fold` combining `B03`, `M5b_byte`, `M5b_char`, and `M3`. Evaluate under both uniform Dev Balanced Accuracy AND R03 prior-shift / length-shift stress tests so calibration does not overfit Dev's uniform class balance.

### Priority 2 — Stronger Independent Dense Encoders & Multi-Representation Neural Track (`M3+`)
- **Why**: `M3` (`ModernBERT-base`, `149.6M` params, `max_length=384`) already achieved the best single-model LogLoss (`2.0836`) and dominated `kimi-k3` (`0.350`) and `claude-opus-5` (`0.533`), yet ran with fixed 6-epoch un-tuned hyperparameters and max-length padding (`384`).
- **Proposal**:
  1. Dynamic batch padding (`padding=True` per batch instead of fixed `384`) for `~2.5×` faster MPS training with identical math;
  2. Multi-backbone diversity (e.g., DeBERTa-v3-base / DeBERTa-v3-large or RoBERTa-large / BGE / ModernBERT-large within Kaggle 9h offline budget) with fold-internal validation/regularization (label smoothing, layer-wise LR decay, multi-sample dropout, head+tail truncation for `>384`-token texts);
  3. Auxiliary **sibling-contrastive / hierarchical family + fine-grained head** targeting the four R04 sibling bottlenecks (`gemini-3.6/3.7/3.8-flash`, `glm-5.3/5.3-flash`, `gpt-5.6-luna/sol/terra`, `claude-fable-5`).

### Priority 3 — Preconditioned Sparse + Richer Tokenizer/Structural Features (`M2+`)
- **Why**: Cross-tokenizer features gave `+1.37pp` on short texts (`≤70` words), and `B03` L-BFGS hit `max_iter=1000` due to sparse/dense block scale mismatch.
- **Proposal**: Block-L2-normalize dense stylometric + cross-tokenizer features before stacking with TF-IDF (cuts fit time `~10×` and achieves clean convergence), add 1–2 additional open-license tokenizers (e.g., Llama/Mistral/Gemma BPE vocabularies, tokenizer files only) for richer fertility/subword-boundary signatures, and test length-debiased (`no_raw_length`) sparse experts in the ensemble for length-shift robustness.

### Priority 4 — Genuine Causal-LM Perplexity Features (`M5a`) — Controller Gate Required
- **Why**: Pure from-scratch byte/char n-gram LMs already delivered `78%` disagreement with `B03` and `+4.08pp` blend synergy despite using zero neural world knowledge. True open-weight 1B–4B causal LM token log-likelihood/entropy/rank profiles (`M5a`) are expected to provide a much stronger generative fingerprint — especially for subtle sibling separation (`glm-5.3*`, `gpt-5.6-*`).
- **Controller Decision Needed**: Approve downloading 1–2 small Apache-2.0/MIT causal LMs (e.g. `Qwen2.5-1.5B` / `Qwen3-1.7B` or `SmolLM2-1.7B` / `Llama-3.2-1B` / `Gemma-2-2B` within disk and Kaggle offline limits) specifically for feature-only log-likelihood/perplexity extraction.

---

## 3. Governance & Workflow Commitments Carrying Into R05

1. **Lockbox Remains SEALED**: Prospective Lockbox (`540` rows / `30` prompts) stays strictly sealed throughout R05 until formal R06 pre-registered single opening.
2. **External Data Remains `admit = 0`**: Do not admit any external corpus unless Controller explicitly clears upstream license/Terms/competition-Rules and row-level provenance gates.
3. **Small-Task, Review-Gated Execution Discipline**: Never bundle large code authoring + multi-hour training loops into a single Codex turn; run local CPU/MPS training directly from Python with per-fold checkpointing, and reuse categorized persistent Codex threads recorded in `research/codex_threads.json` (rotating cleanly at the 450k–650k active context guardrail — note `sol_review` thread `01a24d4b-c6d1-7d41-8da7-09ae53a2ad2b` is ready for a fresh R05 rotation after completing R03 v2 + R04 v1–v4).
