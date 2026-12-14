# S2 route arbitration · Astra · 2026-12-14

`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0` · Pre-score recommendation only

**Request Route 2 (G / B / U / L) first. Request Route 1 (P137_S2, P100 vs D0) second while A400 waits.** Start historical receipt recovery in parallel. If A400 clears before committing the second budget, give S1 D0 + D200 priority for that budget. It answers the designated A-pool question directly. Reserve no GPU for waiting, no standalone D0 and no default P50.

## What the first decision buys

At the supplied estimates, the first experiment costs **less than 1/33** of one 4.95 GPU-h pair. It tests whether a correction helps, whether selective refusal adds value and whether the true class even reaches the top two. In the historical aggregate, 74 of 84 GLM misses left the family. Swapping GLM siblings alone could recover at most 10, with almost no room for losses at a +9 threshold. Measure the new model's candidate ceiling and both directions of harm across all 18 classes. Historical errors cannot identify which new cases are recoverable.

Use [the frozen hard-class proposal, §4](../S1/ASTRA_HARD_CLASSES.md) as the basis for a separate pre-fit lock. G is the fresh global classifier, B adds shrunk class intercepts, U accepts every eligible top-two change, and L can refuse it. Share the frozen representation and heads. For outer fold f, predict with f excluded, calibrate from double exclusions (f,g), and select the refusal threshold on g with calibration from triple exclusions (f,g,h). No historical OOF, external data or external licensing dependency. One passage at a time. Seal all folds before the single authorized evaluation.

- Require L−G ≥9 net hits, both seeds positive, ≥4/5 folds nonnegative, ΔLL ≤0.02, paired 95% ΔBA18 lower bound >0 and positive net after removing the best prompt. A miss stops expansion.
- Only then test L−U for positive gains in both seeds, positive interval lower bound and fewer losses versus G. Require L to beat B in hits with ΔLL ≤0.02. A tie with U or adequate simple B ends the refusal claim. Claim GLM repair only with more GLM true positives, fewer two-way GLM/Claude errors and no net increase in cross-provider errors. Passing supports a request for independent validation.
- A low candidate ceiling argues against further reranking spend. Neither result estimates the return to external training. Keep the P137 design fixed regardless of G/B/U/L outcomes. Both studies repeatedly use the same 50 development prompts. Their scores cannot serve as independent confirmation.

**Why fund P100 second.** It directly tests replacing repeated official positions with public answers at fixed update count and 2:1 fixed-to-replacement loss mass. The [pool audit](P137_PUBLIC_POOL_AUDIT.json) records 137/137 Vertex AI Express `gemini-3.7-flash`, 2,466/2,466 requested = served, zero proxy, zero R03 leaks and zero A400 raw-answer overlap. I rechecked the local file digest, group completeness, label sets, quality flags and selection using metadata only.

Each topic has **14–18 distinct target lengths**. The upstream generator sampled `target_words` per prompt × model from the official `train.csv` word-count histogram [40, 250]. Class means span 106.52–123.55 words. The upstream `passes_funnel` filter requires <3 shared 8-grams with competition passages (observed maximum 0). Thus topic matching leaves length cues and competition-dependent selection. Report class-level requested and actual lengths and fold-training-defined length slices. A gain supports further study of this public recipe only. A miss stops public expansion without ruling out A400. Neither outcome warrants a new collection purchase.

## Consolidated Approval Bundle

Approve each item separately. All costs are planning estimates in L40 GPU-hours (the hardware in [the cost reference](../S1/RUN_MATRIX.csv), called L400 in the brief). Bind finite caps before launch. Training approval never grants scoring permission. Require independent replay on the same sealed join. No new paid calls, protected data access or competition use.

| Order and requested decision | Conditional scope and estimated cost | If declined or blocked |
|---|---|---|
| Parallel now · User exports, Controller verifies | OpenRouter Activity CSV for 2026-12-11 through 12 and all 40 completed Aliyun Qwen batch output JSONLs. Obtain authenticated result-to-receipt mapping and remaining route, settings and completion evidence including Kimi and both GLM versions. Request controlled boundary proof and rights review. **0 GPU-h, $0 new generation.** | Keep A at zero and proceed only with separately cleared studies. No guessing by timestamp, rebilling, generation or backfill. |
| First · Route 2 | Separately approve the §4 lock, implementation and remote execution on R06 Dev50 alone. 50 prompts, 900 passages, ≤900 frozen forwards, 50 small-head fits and 75 calibration pairs. **<0.15 GPU-h** estimated. | Skip it. Consider the next independently cleared pair without borrowing any outputs. |
| Second while waiting · Route 1 | Approve local use of all 137 candidate groups after attribution and terms review, isolated P137 integration and backend clearance, then a fresh D0 + P100. **100 groups, 1,800 external rows ×4 per epoch, 20 fits, ≈4.95 GPU-h.** P50 off. Optional nested 50 groups, 900 rows ×8, descriptive only, +10 fits and ≈2.475 GPU-h if locked before fitting. | Declining P50 leaves the primary intact. If P100, licensing or integration is declined, skip the public study. No P50 substitute. |
| When A clears · S1 | Prefer uniform exclusion of short answers. Confirm ≥200 admitted whole groups and exact tier feasibility under S1. D0 + D200 uses 3,600 external rows ×2 per epoch, 20 fits, **≈4.95 GPU-h** separately. If ready before the second commitment, defer P137. | Preserve WAITING_A400 until evidence and authority exist. No partial D400 or R12. Any later pair needs its own budget. |

First plus one pair is roughly **5.10 GPU-h** using the planning figures. Both independent pairs plus Route 2 would be roughly **10.05 GPU-h** without P50. No shared D0 credit. If scoring is declined, keep predictions sealed. If all execution is declined, stop at these two documents.

**A400 accounting.** [Exact intersections](A400_S2_EXACT_INTERSECTIONS.json) and [receipt audit](A400_AND_PUBLIC_S2_AUDIT.md) give `N_tech = N_admit = N_comp = 0/400`, including 0/397 locally linkable 3.7 receipts. G1 covers 5,157 new cells at the controlled boundary, G2 the 397 served-version proofs, G3 the 4,757 route/version/completion records and G4 the original source and six-provider sign-offs. Each alone unlocks **0** today. Exports alone cannot establish every link or clear rights. Competition clearance remains separate.

Of 400, 46 incomplete groups leave 354 with all texts, including 348 with all five Claude answers in the original source and six needing routed evidence. Two cross-block duplicates and 26 groups with 27 short Gemini cells are disjoint within the 348. After all applicable checks, uniform removal of groups with residual answers under 70 words gives ceilings **320** (original Claude only) or **326** (including the six). Keeping those groups gives **346** or **352**. These are conditional ceilings. Missing evidence, reroutes or truncations can reduce them. All four ceilings reach D200 and fall short of 400/400.

## S2 real backend · targeted spot-check

**FAIL for production clearance.** Static review of `runs/NTL-D400/S2_backend_copy/src/whatsllm/experiments/d400/` against [the existing verification receipt](S2_BACKEND_VERIFICATION.json). The receipt reports 30/30 synthetic tests on a small real DebertaV2Model with CPU FP32 and a synthetic tokenizer. No tests, training, GPU work or Dev50 scoring were run here.

| Check | Finding and consequence |
|---|---|
| LoRA versus frozen base | **PASS on implementation structure.** `s1_model.py:83–95,126–160,252–288` freezes the base, keeps it in eval, adds trainable top-half query/value residuals and permits gradients. `s1_trainer.py:152–178,419–437` restricts AdamW to adapters and head. The synthetic assertion in `runs/NTL-D400/S2_backend_copy/tests/test_s2_real_backend.py:165–167` checks a change anywhere in the trainable set and frozen equality. Head movement alone could pass. Verify adapter and head deltas separately and parameter identity after the device move at `s1_trainer.py:366,389` before accepting CUDA evidence. |
| Checkpoint and recovery | **PASS for the tested CPU update boundary, blocked for CUDA resume.** `s1_model.py:212–227,358–417,448–502` uses local safetensors, hash manifests, trainables, head RNG and AdamW state. No executable serialization path found in the six modules. Reported resume max difference 0.0. At `s1_model.py:488–489,519–522` restored moments remain CPU clones. `s1_trainer.py:368–389` moves only the model. CUDA AdamW cannot resume with CPU moments. The production call at `s1_trainer.py:730–748` supplies no mid-fit save/resume options and saves only after completion. Require final-device state and uninterrupted versus resumed equivalence before relying on recovery. |
| Single-passage inference | **PASS.** `s1_trainer.py:473–485` and `s1_infer_seal.py:104–122,159–191,205–214` enforce integer batch size 1, text-only tokenization, eval mode and a finite 1×18 output. The reported shuffle/repeat/unrelated difference is 0.0. |
| One label join and CLI | **BLOCK.** Within one ledger, `s1_scorer.py:429–468` locks, reserves before joining, reuses completion and refuses stale entries. Existing counted callbacks equal 1 across concurrent, repeated, renamed-export and restart cases, 0 on stale. The report field at line 518 is a literal. No explicit skip-authorization switch, but **`s1_cli.py:445,363,381`** lets the caller choose the ledger. `s1_scorer.py:342–344,411–419,429` scopes the reservation to that directory. A fresh directory for the same authorized seal permits another join. Bind one canonical ledger to the authorization and reject directory changes before any label read. Require a counted cross-directory test with cumulative `calls["n"] == 1`. |
| Receipt integrity | **PASS for reroutes.** `s1_receipt_audit.py:74–108,188` quarantines served 3.8 under a 3.7 request without reassignment. Lines 21–33 require an existing key map. **Block admission based on receipt PASS alone.** Lines 94–97 and 155–158 count a matching `length` finish as linked, so a truncated answer can still yield audit PASS. Require independent final-answer checks and quarantine truncations. |
| P137 execution | **BLOCK.** `s1_cli.py:324–341` parses only D-prefixed primary tiers and `s1_trainer.py:287–288,584–589` accepts S1 arms and bindings only. Require an independently bound P137 entry point preserving the exact numerical recipe. Never rename P100 to D100. |

**Remote safety also blocks launch.** Failure cleanup at `s1_model.py:423–424` and `s1_scorer.py:370` deletes staging artifacts, contrary to remote zero deletion. Preserve failed staging artifacts. Verify that the physical UUID checked at `s1_trainer.py:635–646` is the device used at line 728 under any CUDA remapping. Meter actual use independently because line 776 returns a constant zero. No backend files were changed.

## Independent P137 lock

[Registry](P137_PUBLIC_CONTRAST_REGISTRY.json) · `p137_scientific_config_sha256` = `424942db735fd7d2f694f1eb25af67277da494bdebac8fd1ecec7a7b7dc2de5d`

The audit supplies domain counts. This registration fixes deterministic within-domain membership by salted group hash and pins both ordered-list digests. P50 is a strict subset of P100. No prompt identifiers are published. The scientific digest includes the allowlist and all definitions. Remove only the self-digest and these eight top-level keys in the pinned runtime order, then hash sorted compact UTF-8 JSON without a trailing newline.

1. `p137_snapshot_sha256`
2. `p137_manifest_sha256`
3. `p137_nested_tiers_sha256`
4. `p137_run_matrix_sha256`
5. `training_authorization_sha256`
6. `execution_lock_sha256`
7. `sealed_predictions_manifest_sha256`
8. `scoring_authorization_sha256`

All eight are null. The first six must be verified before fitting and all eight before scoring. The lock grants no authority. S1, original D400 and R12 retain their own comparisons and permissions.
