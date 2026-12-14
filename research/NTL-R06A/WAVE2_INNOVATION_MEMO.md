# NTL-R06A Wave 2 | Dev-50 experiment design

**Decision.** Test whether official-only refinement recovers attribution signal lost under D2 training,
whether a larger causal encoder or a cross-scale fingerprint contributes independent information,
and whether any resulting gain survives a prompt-held-out ensemble comparison.
This is a design for later execution. All estimates below are spending limits or planning assumptions.
The primary endpoint throughout is pooled 18-class balanced accuracy (BA) on frozen outer predictions.
LL denotes mean multiclass log loss in natural logs. A positive ΔBA and a negative ΔLL favor the candidate.
Use unrounded scores and inclusive thresholds. Every gate requires complete coverage and all integrity checks.
An observed miss is FAIL; missing coverage, missing lineage or a timing stop is INCOMPLETE, with its reason.

## 1. Starting evidence and unit of comparison

| Dev-50 predictor | BA | LL | Role |
|---|---:|---:|---|
| B03_D2 | 0.3311 | 2.1923 | Lexical reference |
| E1a ModernBERT-large D2 | 0.3278 | 1.9936 | Encoder control |
| E1c DeBERTa-v3-large D2 | 0.2500 | 1.9612 | Predicted class counts span 9–117 |
| E2a Qwen3-4B LoRA | 0.2989 | 1.9568 | Causal classifier reference |
| M7C-2 | 0.2122 | — | Missed its +1 pp blend gate |
| E4_hier_ce_only | 0.2922 | — | Adding sibling margin hurt |
| E5_span_uid_fusion | 0.2856 | — | Wave-1 fusion reference |
| logpool_7group_equal | 0.4122 | 1.7618 | Zero fitted weights; macro F1 0.3984 |

The eight-model any-correct oracle was 0.7767. It uses the answer to select a prediction
and measures disagreement headroom only. The equal pool correctly identified 5/50 glm-5.3-flash
examples (19 predictions), 7/50 glm-5.3, 11/50 gpt-5.6-terra, 12/50 kimi-k3 and 14/50 gpt-5.6-sol.
It assigned 81 rows to claude-opus-4-6 (support 50). Report those counts beside BA and LL.
Freeze the class list and decision rules now. No hand-selected sibling margins or class boosts.
Wave-1 evidence comes from INNOVATION_DESIGN_MEMO.md and headline fields of artifacts/unified_blend_summary.json.
Use the recorded groups, member identities and probability normalization for baseline replay.

## 2. Common data, computation and output contracts

1. Authenticate split SHA-256 `2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`.
   Read only the approved Dev-50 projection, frozen assignment metadata and the R06 admission inputs.
   Never open train.csv, Holdout-100, Lockbox text/labels, raw notebooks or a general-purpose data crawler.
2. Validate 900 unique Dev IDs, 50 prompts × 18 canonical labels, exactly one row per prompt/label.
   Outer k=0..4 holds out 10 prompts/180 rows; each of the remaining 40 contributes all 18 rows.
   Preserve the official row IDs, canonical class order and frozen fold mapping at every join.
3. D2 admits exactly the manifest-approved P1/P2 rows after the existing linked-component exclusions.
   Authenticate file digests and admission row identities; require 3,233 unique external rows,
   disjoint IDs and no linked component or duplicate text crossing an assessment boundary.
   Any discrepancy blocks that run. The admission manifest is the entire external-data authorization.
4. D2 = 720 official + 3,233 external = 3,953 rows/fold. Set N to the actual fit-set size.
   Within each class c, official weight is 2N/(54 n_off,c); external weight is N/(54 n_ext,c).
   All P1/P2 rows of the same class have equal external weight. Verify mass in FP64.
   For neural updates use sum(weight × row loss)/actual accumulated row count, including partial updates.
5. Stage 2 uses the 720 official outer-train rows only, weight 1; each class has 40 examples.
   Every learned object inherits its training prompt set, including heads, scalers, IDF, thresholds,
   calibration and anchor weights. Text alone enters the deployed prediction function.
   IDs, groups, source flags and folds serve routing, weighting or auditing only.
6. One fixed seed per fold, one final checkpoint, no score-based early stopping.
   Common seed 20261207+k matches E1; epoch permutations use seed+zero-based epoch.
   Reset RNG deterministically at stage changes (stage-2 seed = fold seed+1000).
   Persist seeds, versioned config, runtime/image digest, code SHA-256, input digests,
   immutable HF revisions, tokenizer files, model type, dtype and train/predict ID-set digests.
7. Use scratch-free, offline synthetic contract tests locally. All real fitting and inference in this
   design run on Modal; Mac duties are byte accounting, static checks, dispatch and result inspection.
   Fetch each pinned HF snapshot directly in a Modal CPU function into the Volume, verify file SHA-256,
   commit and release. GPU consumers reload the Volume and use local_files_only=True.
   Use only base/pretrained weights specified here, no competitor adapters, GLM weights or remote code.
8. Expand the Mac upload manifest before launch, including implicit Modal source/image mounts.
   Allow only necessary .py files under src/whatsllm/ and the five individually authorized data/metadata
   paths in CODEX_CONTEXT_AND_SAFETY.md. Prefer existing verified Volume copies; E9 sends code only.
   Count aggregate uncompressed bytes of every transmitted file, including duplicates across mounts,
   per job; reject totals >=10,000,000 bytes even when each file fits. Disable implicit project mounts.
   Reject directory uploads, symlinks/path escapes, caches, credentials, weights, features and runs/.
   A missing large Volume input is a dependency failure; no Mac upload or multipart workaround.
9. Use one-shot modal run, single_use_containers=True, min_containers=0, max_containers=1 per function,
   scaledown_window=2, explicit timeout=2700 s or shorter. Serialize billed GPU jobs.
   Budget cold start, model load, scoring, serialization and Volume commits inside the invocation.
   Require an exit before 2,550 s including flush; 2,700 s is the hard platform limit.
   After each job verify zero active billing containers/apps. Preserve all artifacts.
10. Use immutable attempt paths under /vol/runs/NTL-R06A/W2/<config_digest>/<variant>/outer_<k>/.
    Write fold_oof.parquet, fold_report.json, learned state and artifact_manifest.json with byte sizes
    and SHA-256. Write the manifest last, commit per fold, reload and verify digests and key coverage.
    Reuse only a verified exact configuration, split, fit-set and HF revision. Resume under a fresh
    attempt ID after an interrupted write. Never overwrite a prior fold or mix precision/length variants.
11. Aggregate verified folds into oof.parquet. Columns are id, prompt_id, r06_dev_fold, model (truth),
    pred_model (argmax; first canonical label wins ties), then prob_{label} in CANONICAL_LABELS order.
    Require 180 unique rows per fold, 900 total, finite [0,1] probabilities and row sums within 1e-5.
    Require Arrow metadata and manifest fields training_scope=LOCAL_RESEARCH_ONLY,
    competition_submission_scope_status=NOT_SUBMISSION_CLEARED, split SHA, experiment ID and label order.
12. For whatsllm.metrics.evaluate_predictions(truth, pred, probs), truth and pred both have id,model.
    Construct probs by selecting id and ordered prob_{label}, stripping the prefix from those 18
    columns to give the **bare CANONICAL_LABELS**. Never pass truth as prediction or metadata as scores.
    All score comparisons join by ID and verify prompt/fold identity first.
13. Save non-executable numeric formats: safetensors for weights, JSON for config and sklearn inference
    state, parquet for rows. No pickle/joblib, object arrays or serialized estimator objects.
    If reading an approved legacy PyTorch tensor checkpoint, verify digest first and use weights_only=True.
14. On Volume, aggregate oof.parquet, metrics.json, timing.json and manifests per variant.
    Later validated local run reports belong in reproduction/runs/<run_id>/; this memo changes no run state.

## 3. Timing and credit envelope

Ledger anchor: real credit $16.15, real spent $13.85, formula-to-real multiplier about 1.23.
The soft cumulative stop $27.50 leaves $13.65 real headroom; hard stop $28.50 leaves $14.65.
GPU rates are L40S $1.99/h, A10 $0.99/h and L4 $0.74/h. No L4 time allocated here.
Meter actual aggregate container-wall seconds, including failed probes. Preserve raw GPU formula
and its ×1.15 reserve as separate ledger fields. The observed ratio is $13.85 real / $11.2803
conservative ledger spend. Apply it to the reserve-inclusive basis for dispatch decisions.

| Track | Allocation | Planned maximum usage at quoted rates | Formula allowance |
|---|---|---|---:|
| E7 | L40S | 3,790 s ÷ 3 variants ≈ 1,263 s per 5 folds | $2.10 |
| E6 | L40S | 7,950 s ÷ 2 variants = 3,975 s per 5 folds | $4.40 |
| E8 | A10 + CPU | 2,180 s A10 ($0.60) + $0.15 CPU | $0.75 |
| E9 | CPU | $0.15 for reading, fitting and bootstrap; excludes base GPU refits | $0.15 |
| Total | | $7.10 GPU + $0.30 CPU | $7.40 |

The nominal envelope leaves $3.10 against $10.50 even when charging CPU to the same ceiling.
Applying the reserve and observed ratio to the entire $7.40 gives a conservative $10.47 real
increment. Spending $10.50 raw at those multipliers would project $14.85, above soft headroom.
Use $10.50 as an absolute raw GPU ceiling; also enforce the real soft stop including CPU/storage.
Before every dispatch project outstanding work, failed probes and reserve against **both** limits.
Unspent allowance covers measured overruns or certified inner-input production only after repricing.
Log start/end UTC, actual seconds, GPU/CPU, cost basis, reserve, UI observation age and remaining credit.
No launch on a stale balance that cannot establish headroom; no automatic account switch.

For fold-0 preflight sample timed updates from representative length bins of fit texts, using the
production kernels, physical batch, backward pass and checkpointing. Synchronize CUDA before/after.
Measure cold load, prediction and commit on the intended artifact size; budget each invocation's startup.
Project each stage using measured seconds/update × exact update count; use 1.15 × the projection
including fixed costs to admit further work. Debit probe wall time once even if the probe aborts.
Timing probes that update a model must either be the exact scheduled prefix or restart from pristine state.
Use fixed projected-price and timing gates only; release no quality scores until all five folds are sealed.

## 4. E7 | Can official-only refinement repair decision boundaries?

Modal script: `src/whatsllm/experiments/r06a/modal_r06a_wave2_e7_encoder_refinement.py`
Offline tests: `tests/test_r06a_wave2_e7_encoder_refinement.py`

**Primary candidate E7a.** Treat the complete Stage-2 intervention as one change. Compare the saved
three-epoch D2 checkpoint (arm A) and its two-epoch refinement (arm B) on identical validation IDs.
Also compare arm B with the frozen E1a OOF at full precision. E1a used four D2 epochs.
It is the historical performance reference; A/B at the fork identifies the incremental refinement effect.
Report all three pairwise deltas. Do not initialize Stage 2 from the four-epoch E1a checkpoint.
E7b and E7c independently repeat the fork test to measure transfer across encoder architectures.

| Variant | Pretrained repo | Stage-1 peak LR at top | Physical × accumulation | Decay per lower block |
|---|---|---:|---:|---:|
| E7a | answerdotai/ModernBERT-large | 2e-5 | 16 × 2 | 1.00 |
| E7b | BAAI/bge-m3 | 2e-5 | 8 × 4 | 0.90 |
| E7c | microsoft/deberta-v3-large | 1.5e-5 | 8 × 4 | 0.92 |

- Use each pinned backbone's native tokenizer and classification representation. E7a/E7c reuse E1's
  sequence classifier and tokenizer path (ModernBERT SDPA; DeBERTa slow SentencePiece/eager).
  E7b loads only the XLM-R encoder and uses first-token hidden → dropout 0.1 → dense H→H →
  tanh → dropout 0.1 → 18 logits. Initialize new linear weights N(0,0.02²), biases zero.
- Max length 512 including tokenizer specials, right truncation, dynamic right padding.
  Stage 1 uses the native E1 head settings on E7a/c. Full fine-tuning, FP32 master parameters,
  bf16 autocast and FP32 loss. AdamW (0.9,0.999), eps=1e-8, wd=0.01, grad norm clip 1.0.
  Use E1a's all-parameter weight decay for the matched historical settings.
- LLRD multiplies peak LR by d^(L-1-j) for block j=0..L-1, embeddings by d^L,
  final norm/pooler/head by 1. Multiply every group by the same schedule.
  Stage 1 trains exactly three D2 epochs, 124 updates/epoch = 372, effective batch 32.
  Warm up linearly for ceil(0.10 × updates), then linearly decay to zero, as in E1.
- Freeze a detached copy of Stage-1 parameters before the fork. Arm A scores its final checkpoint.
  Arm B starts from the identical serialized bf16 fork (upcast to FP32 masters); anchor that same state.
  Reset AdamW; Stage 2 peak LR 5e-6 for head/top, same LLRD, batch and clip.
  Two official-only epochs, 23 updates/epoch = 46, five warmup steps, then linear decay.
- Stage 2 uses two independently dropped-out encoder forwards. At the input to the final affine
  classifier use four independent p=0.15 dropout masks per forward, replacing its final dropout.
  Average the four per-mask CE losses for each forward. Define p and q as softmax of the respective
  mean logits. Row loss = mean CE of both forwards + 0.5 × [KL(p||q)+KL(q||p)]/2, FP32.
  Use normal train-mode backbone stochasticity. In evaluation all dropout is off; one forward.
- L2-SP per update = 0.01 × mean over trainable weight matrices of
  ||W−W_fork||²_F / (||W_fork||²_F + 1e-8). Exclude bias/norm vectors.
  Apply once after accumulation, before clipping. Anchor is gradient-free throughout.
- Save fork and refined floating weights in CPU bf16 safetensors, integers unchanged.
  Generate official OOFs from reloaded serialized arms. Compare same-batch live-rounded vs reload
  on 16 canary texts: max absolute probability error <2e-3 and zero argmax changes.
  Use a new dtype/version manifest; the Wave-1 FP32 checkpoint validator remains specific to E1.
- **PASS E7a** when B gains ≥0.010 BA over E1a and ≥0.005 over A, with ΔLL≤0 vs E1a.
  **PASS E7b/c** individually when B gains ≥0.005 BA with ΔLL≤0 vs its own A.
  Also report B vs E1a (b), B vs E1c (c), count extremes and the five weak recalls.
  E7a defines the track headline. Secondary wins keep their own variant IDs.
- **Timing.** Per variant time 8 Stage-1 and 6 Stage-2 updates on fold 0, including R-Drop.
  Stop if projected five folds including probes/commit exceed 1,263 L40S seconds
  or peak reserved GPU memory >42 GiB. Verify a full fold 0 before dispatching 1–2 and 3–4.
  Recompute using actual fold-0 wall time at each boundary; return completed folds on a stop.
- **Offline contracts.** Use an instrumented tiny encoder to assert a common fork hash, detached anchor,
  zero initial and positive displaced penalty, independent reproducible dropout masks, correct layer LRs,
  exact D2 mass/tail scaling, official-only Stage 2, and no gradient or input from outer k.
  Apply all Section 2 schema/upload checks to A and B, and inject a wrong-dtype checkpoint.

## 5. E6 | Do larger causal representations add information beyond E2a?

Modal script: `src/whatsllm/experiments/r06a/modal_r06a_wave2_e6_causal_fusion.py`
Offline tests: `tests/test_r06a_wave2_e6_causal_fusion.py`

**Primary candidate E6a** uses Qwen/Qwen3-8B-Base. **E6b** uses allenai/OLMo-2-1124-7B.
Compare each to frozen Qwen3-4B E2a. This is a system comparison across size, pooling and training
recipe. Save Stage-1 and Stage-2 probabilities to measure refinement at fixed size and pooling.
Both variants get the same fold assignments, mass contract and fixed stopping rule.

- Load the HF base transformer without vocabulary projection, in bf16; freeze all original weights.
  Use pure PyTorch LoRALinear around q_proj, k_proj, v_proj, o_proj and gate_proj, up_proj, down_proj
  of the **top 12 transformer blocks**. Verify each path and input/output dimension against the pinned
  config. The layer range preserves rank and all attention/MLP targets within the adapter size budget.
  Delta output = (32/16) B A dropout(x,0.05); A Kaiming-uniform, B=0; adapter math and weights FP32,
  cast delta back to the base output dtype. No trainable embeddings, base norms, biases or lm_head.
- Enable non-reentrant gradient checkpointing; use_cache=False, SDPA, dynamic right padding.
  Retain just the last four block outputs needed for pooling with autograd intact.
  Compute softmax(a_1..a_4) in FP32, a initially zero, and mix the four states per token.
  Omit padding and structural tokens in pooling. If tokenization yields zero content use one EOS
  as a valid fallback token with the same policy at training and inference.
- On mixed states h compute content-masked mean m, last valid state l and attention vector v.
  Attention scores = uᵀ tanh(W h), W: H→64, u: 64→1, no biases, softmax over valid positions.
  Set g = softmax(b), b initialized to three zeros. Head = LayerNorm(g₁m+g₂v+g₃l),
  dropout 0.10 then linear H→18. Xavier-uniform head matrices, zero biases; train the fusion
  scalars, attention, norm and classifier in FP32. Keep the whole head in the state allowlist.
- Stage 1: one full D2 epoch (124 updates), AdamW LR 1e-4 adapters / 3e-4 head, clip 1,
  betas=(0.9,0.999), eps=1e-8, wd=0.01 on matrices only. Linear warmup 13 updates then linear decay.
  Stage 2: reset optimizer, two official-only epochs (46 updates), LR 2e-5 / 5e-5,
  warmup 5, same decay. Batch 4 × 8 for both stages. Fixed final checkpoint each.
  Stage-2 L2-SP uses E7's normalized matrix penalty with coefficient 0.01 on adapters and head;
  use denominator max(||W_fork||², 1e-4 × numel(W)) for near-zero LoRA factors.
- Use content IDs without added specials, retain up to max_length content tokens.
  Default cap 512. Predeclare one reduced recipe: cap 320, same epochs/rank/targets and batch;
  bucket fold-train texts by token length in seeded permutation windows of 128, sort each window
  into adjacent microbatches to limit padding (both caps). Record p50/p95/max and padded tokens/update.
  Dev texts max out at 267 **words**; Wave 1 observed 0% above 512 tokens.
  On CPU count untruncated lengths with **each actual tokenizer** and publish counts >320 and >512
  for Dev and admitted external separately. Do not infer token coverage from word count.
  Use 320 only if it covers every Dev row; report external truncation. Length audit uses no labels.
- Serialize only adapter+head tensors, safetensors; FP32 training and FP32 saved tensors.
  Compute exact bytes before allocation: 4 × [Σ_target 16(in+out) + head/fusion scalars].
  At 12 adapted blocks this targets roughly 40–90 MB/fold, depending on config. Reject a final file
  above 90,000,000 bytes or containing any frozen weight. Keep only final adapter+head per fold;
  Stage-1 anchor remains in memory; archive its probabilities and hash. No optimizer/backbone export.
  Cold reload pinned base + adapter/head and require same-batch Δp<2e-3, zero argmax changes.
- **PASS per variant**: standalone ΔBA≥0.010 and ΔLL≤0 vs E2a. Track primary is E6a.
  Report fixed log pool 0.8 Wave-1 equal + 0.2 candidate (weights on log probabilities)
  vs Wave-1 equal and vs identical 0.2 E2a addition. Mark these as diversity diagnostics.
- **Fold-0 preflight**: dedicated L40S, peak reserved ≤42 GiB. Time 8 complete Stage-1 and
  6 Stage-2 updates on outer-train data plus startup, scoring, serialization, cold reload and commit.
  Admit 512 only if 1.15-padded estimate ≤780 s/fold inclusive and five folds + probes ≤3,975 s.
  If either condition fails or 512 OOMs, stop that attempt; debit it, then try the verified 320
  recipe once if headroom permits. Abort variant if reduced recipe fails either time test or OOMs.
  A shorter cap that saves no padded tokens offers no assumed speedup. Never extrapolate from forward alone.
- Run fold 0 separately and reuse its committed result; require actual inclusive time ≤780 s.
  Next chunks [1,2] and [3,4] each get timeout=2700. Charge all invocation startups; limit each
  chunk forecast to 2,550 s, including 120 s final flush margin, and track remaining variant dollars.
  Stop before starting another fold if it cannot finish and commit. No speculative concurrent jobs.
- **Offline contracts.** Verify exactly 12×7 replacements, shapes/size, zero-delta initial parity,
  frozen gradients, FP32 adapter/head grads under checkpointing, padding/last-position invariance,
  common text length policy, simplex fusion weights, no base tensors in export, reload parity,
  fake-clock abort at both caps, stage isolation and Section 2 OOF/upload contracts.

## 6. E8 | Complementary lexical views and cross-scale likelihoods

Modal script: `src/whatsllm/experiments/r06a/modal_r06a_wave2_e8_fingerprints.py`
Offline tests: `tests/test_r06a_wave2_e8_fingerprints.py`

**E8a/B04** asks whether style and tokenizer fertility add value beyond B03_D2.
**E8b** asks whether relative model scale supplies signal beyond a single LM's surprisal.
All learned classifiers use D2 on their current fit partition. For every outer fold,
use the four other frozen ten-prompt blocks as calibration splits. Fit each base pipeline
on 30 official prompts + admitted external; predict raw scores on the excluded ten.
Fit temperature on the 40 prompts' inner OOF scores only; refit the pipeline on 40 + external
and apply its frozen temperature to the ten outer-test prompts. Inner stages recalculate D2 weights.

- E8a view 1: case-sensitive raw word TF-IDF, token_pattern=(?u)\b\w+\b, ngrams 1–2,
  min_df=2, max_features=60,000. View 2: raw char TF-IDF, analyzer=char, ngrams 3–5,
  min_df=3, max_features=100,000. Both use smooth IDF, sublinear TF, row L2 norm;
  vocabulary, pruning and IDF fit inside each base-training partition, including for calibration.
- View 3: counts of Unicode codepoints, UTF-8 bytes, whitespace words, nonempty lines,
  punctuation-delimited sentences (split on [.!?。！？]+, count nonblank segments);
  mean and population SD of word lengths; fractions of uppercase, digits, whitespace and
  Unicode punctuation per codepoint; counts per 100 words of backticks, colons, question marks,
  newlines, hyphens and asterisks; distinct whitespace words / total. Clamp denominators to ≥1.
- View 4: frozen ModernBERT-large, bge-m3 and Qwen3-8B-Base tokenizers, add_special_tokens=False,
  no truncation. Per tokenizer: token count, tokens/word, tokens/codepoint and bytes/token.
  Add three pairwise log token-count ratios (listed tokenizer order; add 1 to counts).
  Fixed tokenizers run on CPU. No ID, source, label or prompt-level frequency is a feature.
- Z-score dense features with fit-only mean and population SD (zero SD→1), clip to ±8.
  Concatenate sparse word and char matrices with dense standardized features for multinomial LR
  (C=1, L2, lbfgs, tol=1e-5, max_iter=500) and LinearSVC (C=0.5, squared_hinge, OVR,
  dual=True, tol=1e-4, max_iter=5000). HGB uses dense features only: log_loss, max_iter=100,
  learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, max_bins=63,
  l2_regularization=1, early_stopping=False. Pass row weights to all learners; use fold seed.
- Convert LR/HGB probabilities to log probabilities with 1e-12 floor; SVC uses raw OVR margins.
  Reorder sklearn classes to canonical labels. Fit one scalar T per learner by minimizing mean
  inner official LL over T∈[0.35,4], bounded 1D search xatol=1e-5. Apply softmax(scores/T).
  E8a OOF is fixed arithmetic mean of the three calibrated distributions.
- E8b uses frozen Qwen/Qwen3-8B-Base and Qwen/Qwen3-1.7B-Base in separate bf16 A10 passes.
  CPU cache first. Forward only, SDPA, batch 2, windows up to 320 positions including left EOS.
  For long texts use overlapping windows (stride 160), assigning each target once at its earliest
  available window. Mask padding and context overlap. Stream FP32 vocab tiles of 16 positions.
  Score raw content tokens under teacher forcing; save no vocab logits or source text.
- Verify equal tokenizer normalizer, vocabulary/ID map, token sequence and target byte spans
  for both models before subtraction. An alignment failure blocks the paired variant.
  Cache per-row frozen outputs keyed by ID, text SHA, token SHA, window policy and model revisions.
  These label-free features may be reused across outer/inner folds; learned transformations may not.
- For each target define n=−log p(target), h=−Σ p log p, r=1+#vocab(logit>target_logit)
  (ties share rank). For n,h,r form four token series: 8B, 1.7B, 8B−1.7B,
  (8B+1e-6)/(1.7B+1e-6). Aggregate each by mean, population SD and linear quantiles
  [0.10,0.25,0.50,0.75,0.90]: 3×4×7=84 features. Empty content gives zeros plus one empty flag.
  HGB and LR use the same dense features, scalers/calibration and hyperparameters as E8a.
  E8b is their equal probability mean. Paired control keeps the 1.7B summaries and empty flag only.
- Export numeric JSON state sufficient to predict from raw text or verified feature rows:
  ordered token→column map, IDFs, vectorizer settings, scaler, class permutation, LR/SVC coefficients
  and intercepts, HGB baseline and per-class trees (feature, numeric threshold, missing direction,
  children, leaf value including fitted shrinkage), temperatures and schema digest. Reject NaN/Inf.
  Check JSON replay vs reference estimators including threshold equality and missing branches;
  max |Δp|≤1e-6, identical argmax. Pin sklearn implementation version.
- **E8a primary gate**: ΔBA≥0.005 vs B03_D2 and ΔLL≤0. **E8b secondary gate**: for the fixed
  0.8 Wave-1 equal / 0.2 fingerprint log pool, ΔBA≥0.005 and ΔLL≤0 vs the Wave-1 equal pool,
  and ΔBA≥0.005 vs the identically blended 1.7B-only control. Report standalone scores for both.
- **Timing.** CPU-fit one full fold including four calibration fits and JSON replay per learner.
  Extrapolate all five folds, both variants and single-scale control at actual CPU allocation/rate;
  require projected CPU charge ≤$0.15. On A10 time both loads and 64 admitted fit rows stratified by
  length; project token/window-bin times across 4,133 unique rows (900+3,233). Reuse verified features.
  Stop if peak reserved >21 GiB, forecast >2,180 A10 s incl. probe/load/commit, or total >$0.75.
  Run one model per invocation; commit immutable row shards and per-fold classifier artifacts.
- **Offline contracts.** Synthetic unseen words cannot enter a fold vocabulary; held-out outliers leave
  scaler/trees unchanged. Trace every calibrator score back to a fit excluding that prompt.
  Verify hand-computed n,h,r on tied logits, no double-counted window targets, aligned token hashes,
  zero-word and constant-feature behavior, dense-only HGB input, JSON replay and Section 2 contracts.

## 7. E9 | Can honest meta-fitting improve on the fixed family pool?

Modal script: `src/whatsllm/experiments/r06a/modal_r06a_wave2_e9_nested_ensemble.py`
Offline tests: `tests/test_r06a_wave2_e9_nested_ensemble.py`

**Comparators.** Freeze B03_D2 and logpool_7group_equal before reading candidate scores.
Replay their Volume OOFs and validate the four-decimal headline metrics in Section 1 (BA/LL;
also F1 for the pool). Compute deltas against exact replayed scores. Require the historical
run IDs/digests from the Wave-1 ensemble manifest. Read every prediction input from /vol/runs/
after Volume reload. The earlier script's local runs/ fallback and Mac mounts are prohibited.
Inventory all expected OOFs; key family membership by run ID, not filename glob or realized BA.

| Family | Members included in the extended fixed pool |
|---|---|
| G1 lexical | Original B03_D2 + E8a B04 calibrated mixture |
| G2 ModernBERT | Exact Wave-1 G2 (base D2, E1a, E1b, E4_hier_margin, E5) + E7a B |
| G3 DeBERTa | E1c + E7c B |
| G4 causal LoRA | E2a Qwen3-4B + E6a Qwen3-8B + E6b OLMo-2-7B |
| G5 UID | Original M7B tri-90 LR and HGB |
| G6 byte n-gram | Original M7C-0 C0 |
| G7 generative attribution | Original M7C-1 C1n and M7C-2 discriminative shared trunk |
| G8 multilingual encoder | E7b B, bge-m3 |
| G9 cross-scale fingerprint | E8b calibrated LR/HGB mixture |

Use historical G1..G7 exactly for baseline replay. The E4 CE-only diagnostic is distinct from the
margin model in the historical G2. One entry per Wave-2 final variant; fork controls, individual
E8 voters, single-scale controls, oracle and diagnostic stacks do not receive extra votes.
All planned final variants are included independent of gate results. The primary full comparison
requires all members. If production stops early, freeze and name the available subset by digest,
score its equal pool as a secondary comparison and report the missing roster explicitly.

**Producer/consumer boundary for fitted methods**

1. For outer k build test matrix X_test[k] from base fits trained on the other 40 prompts.
   Require exact prediction ID, producer config, training membership, label order and digest per member.
2. Construct X_meta[k] using four inner blocks j drawn from those same 40 prompts.
   For each (k,j), base producers fit on the 30 prompts outside k and j (plus admitted external for D2).
   Score only block j to fill its 180 rows. Assemble 720 rows covering all 40 exactly once.
   Require evidence of both exclusions for all fitted ancestors, through vectorizers, calibrators,
   fine-tuning, checkpoint selection and feature extraction. Label-free pinned features can be shared.
3. Example: a calibrated E8 inner producer fitted on 30 prompts must calibrate entirely inside those
   30. Use their three ten-prompt blocks, 20-train/10-calibrate cross-fits, then refit on the 30.
   A G7 shared-trunk model with an upstream supervised fit must provide the same recursive provenance.
4. Store inner predictions under /vol/runs/.../<member>/nested/outer_<k>/inner_<j>/ with
   fit_prompt_digest, predicted_prompt_digest, upstream manifests, model SHA and fold_oof.parquet.
   Identical 30-prompt train sets can serve both directions of an excluded pair: ten unordered
   pairs instead of twenty fits per member, only if seeds/configs/ancestry match for that reuse.
   For new symmetric fits use seed=20261207+10*min(k,j)+max(k,j), save separate scored partitions.
   Recompute class weights, updates/epoch and schedule lengths from the smaller training sets using
   each member's own recipe. Preserve its epochs, optimizer, LRs, length cap and checkpoint rule.
5. A row sliced from a conventional 900-row OOF generally came from a producer trained on outer k.
   Reject it even if its own prompt was held out. Reject in-sample outer-train logits, external
   stand-in predictions and outer-OOF-fitted Wave-1 entropic weights. No outer-test marginal fitting.
6. Readiness audit precedes training spend: map (member,k,j) to verified Volume objects.
   The $0.15 E9 allowance buys CPU aggregation/meta-fitting; full deep nested refits are unpriced.
   Request a timed producer estimate against available headroom before scheduling any missing producer.
   If full inner coverage is unavailable, run the full fixed equal pool wherever outer OOFs exist.
   Keep strict full-roster fitted comparisons INCOMPLETE. For a predeclared cheaper secondary panel
   use B03_D2, E8a and E8b only, if their inner and outer matrices can all be certified.
   Replay **all four methods on that same panel** (G1,G9); never compare different rosters as a fit gain.

**Four estimators.** Clip per-member p to [1e-12,1], renormalize each row, take log, then average
within family. L_ig is the resulting 18-vector; use FP64 and stable logsumexp.
Every fitted parameter below is estimated separately for k from its four-block X_meta and official
labels. Use mean of within-prompt mean losses; each prompt has 18 rows. Freeze numerical choices below;
no hyperparameter selection on outer predictions.

- **M0, registered primary:** softmax(mean_g L_ig), T=1, bias=0. Zero fitted parameters.
- **M1, entropic pool:** start w=uniform. For each family fit T_g on inner OOFs by bounded scalar
  minimization of prompt LL on [0.5,2.0], xatol=1e-6. Hold temperatures fixed; use SLSQP
  (ftol=1e-9, maxiter=500) to minimize LL(softmax(Σ w_g L_ig/T_g)) +
  0.10 Σ w_g log(G w_g), with 0 log 0=0. Require w≥0, sum w=1, sum w²≤1/min(3,G).
  Save objective, iterations and feasibility residual ≤1e-7. Failed solver gives no fitted result.
- **M2, entropic pool + uniform-prior bias:** freeze k's M1. On X_meta only, take its pre-softmax
  logits z_i. Fit centered b by minimizing mean_i logsumexp(z_i+b) − (1/18)Σ_c b_c
  + 0.005||b||². This calibrates average predicted mass toward the known uniform class prior.
  Set b=d−mean(d), start d=0, use L-BFGS with gradient tolerance 1e-7, maxiter=500.
  Apply softmax(z+b) unchanged on outer k. Record inner/outer predicted counts and ||b||.
- **M3, multinomial LR:** concatenate row-centered 18 logits per family from L_ig (T=1);
  z-score columns on X_meta only, constant SD→1. Fit multinomial L2 LR, C=0.05, intercept=True,
  lbfgs, tol=1e-6, max_iter=1000, uniform row weights. Save numeric scaler/coef/intercept/class order.
  Reject nonconvergence for any fitted method. Do not replace a failed fold with an equal-pool fold.
- All four emit identical outer OOF contracts. Parameter tables identify their outer k and every
  producing input digest; evaluation labels become available only after predictions are committed.

**Decisions and uncertainty**

- E9 primary PASS requires full-roster M0 ΔBA≥0.010 vs Wave-1 equal and ΔLL≤0 vs Wave-1 equal.
  Each fitted challenger separately needs ΔBA≥0.005 and ΔLL≤0 vs M0 on the identical roster,
  plus ΔBA≥0.010 vs Wave-1 equal to qualify as a full-roster research candidate.
  Announce every result under its registered name; do not select the best of four as the primary.
- Paired prompt-cluster bootstrap, 2,000 draws, numpy default_rng(20261207). Sample 50 prompt IDs
  with replacement each draw. Use the same multiplicities, all 18 rows per prompt, for every model.
  Recompute BA, macro F1 and LL on multiplicity-weighted confusion counts and row log losses;
  this preserves repeated draws without passing duplicate IDs to evaluate_predictions.
  Report point Δ, percentile 95% interval (2.5/97.5, linear) and fraction strictly improving
  vs **both** B03_D2 and logpool_7group_equal; also vs same-roster M0 for M1–M3.
  Intervals describe this fixed Dev sample, with no refitting inside the bootstrap.
- Leave-one-family-out: omit each whole G in turn from M0 and renormalize remaining weights.
  For fitted models rerun all inner temperature, weight, bias and LR fits on the reduced family set.
  Report paired ΔBA, ΔLL and Δmacro F1 vs the corresponding full method. Use one unchanged bootstrap
  draw matrix for all ablations. An ablation is diagnostic; it cannot redefine the registered roster.
- Publish per-class table in bare canonical order: support, predictions, TP, recall and Δrecall
  vs each comparator for every method. Include fold-level scores, mean and SD, pooled BA/LL/F1,
  five weak-class mean recall, class count ranges and confusion matrices. Save per_class.parquet,
  bootstrap.parquet, leave_one_family_out.parquet, roster.json, lineage.json and fold-level meta state.
- **Timing.** Pin CPU workers/BLAS threads to 2, memory 8 GiB. Price that reservation from the
  launch account. Time fold 0 with all four methods and its full leave-family-out work, plus a
  100-draw unscored bootstrap timing fixture. Project 5 folds + 2,000 draws + IO at 1.15×.
  Abort if >$0.15 or any scheduled invocation >2,550 s. Split CPU fit by k and bootstrap by
  deterministic draw-index ranges if needed. Splitting changes neither total price gate nor draws.
- **Offline contracts.** Build a 50-prompt synthetic lineage DAG. Inject a producer trained on k,
  an inner j contaminating its scaler, a sliced global OOF, a missing fold, an incomplete family
  and a wrong member digest; each must fail its affected comparison. Verify identical results under
  row shuffling, unchanged fitted parameters when outer labels are permuted, normalized M0 by hand,
  simplex/bias identities, JSON replay, correct duplicate-prompt bootstrap and whole-family ablation.
  Deny local OOF fallback and assert upload byte cap, label adapter and Arrow scope fields for E9.

## 8. Build order and stop decisions

1. Implement shared input/byte manifest validation, immutable fold writers and metrics adapter first.
   Put parameterized contract fixtures in the four test modules named above. Exercise cap−1, cap and
   cap+1 bytes, multiple implicit mounts, sealed-path aliases, swapped probability columns, duplicate
   IDs, shuffled rows, missing metadata, split drift, digest failure and a half-committed fold.
2. Build E9 Volume inventory, historical equal-pool replay and synthetic nested tests before buying GPU
   time. Identify the exact cost owner of missing inner OOFs. Freeze the roster and gate file digests.
3. Build E8a CPU and E7a shared-fork A/B. Complete an admissible fold 0 for each before scaling.
   Cache approved HF revisions on CPU. Write timing results and projected balances at each boundary.
4. Build E6a with adapter-only replay; measure fold 0 at the registered caps. Reuse its frozen Qwen
   snapshot for E8b's independent A10 feature pass. Run E8b single-scale control on the same cache.
5. Complete E7b, E7c and E6b in that order while both spending gates permit. Compute and verify
   final OOFs before opening comparative metrics. Run strict E9 methods at the documented coverage.
6. Deliver exact gate outcomes including INCOMPLETE, paired uncertainty, class counts, aggregate
   cost and reproducing manifests. Stop at local research status. No submission or Holdout evaluation.

**Cut first, in order of marginal cost and evidence lost**

1. Defer new deep nested refits that lack a verified funding path. Retain E9 M0 and the certified
   cheap fitted panel; record the full fitted comparison as pending.
2. Cut E6b before a second large-backbone campaign. Preserve the primary E6a test.
3. Cut E7c, then E7b. E7a retains the controlled intervention against the known ModernBERT baseline.
4. Drop the E8b 8B pass if its A10 probe breaches cap. Preserve E8a and the frozen Wave-1 replay.
5. If primary E6a still fails its verified 320-token preflight, stop it. Preserve E7a, the E9 CPU
   comparison on its explicitly named available roster, and all completed, SHA-verified folds.
