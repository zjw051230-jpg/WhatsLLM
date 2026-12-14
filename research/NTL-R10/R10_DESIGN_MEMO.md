# NTL-R10 | Confusion groups, odds and transfer

{"scope_tag": "LOCAL_RESEARCH_ONLY", "submission_clearance": "NOT_SUBMISSION_CLEARED"}

**Design freeze v1 · 2026-12-12 · ntl-r10-astra-design-v1.** No R10 score, pilot or remote verification was produced for this design. The sole primary contrast is **R10-H02_cond**, α = 0.5, against **r08_Row10_B8** (p0). Ask whether private representations recover errors inside the three specified groups without changing their posterior masses. H/P/F/S priorities are 40/30/15/15 percent of research attention. Preserve the incumbent on a miss. No seed, partition, margin, edge, panel or epoch selection on outer results. Secondary and exploratory wins only nominate follow-up research.

The registry freezes 18 base configs (6 H, 5 P, 3 F, 4 S), including time-conditional H_joint and P04. Conditional blends, the H00 affine companion, parameter and transfer audits, weight controls, F03 controls and S03 are registered outputs within these families. Only the named H02_cond output has primary status.

## 1. Evidence and frozen population

`research/CODEX_CONTEXT_AND_SAFETY.md` section 7 governs. The archived evidence is `research/NTL-R09/R09_RESEARCH_DECISION.md`, `failure_report.md` and `CANDIDATES.json` in that directory. None of 75 new R09 predictors met the practical gate. Raw D04+B8 got 406 versus 397 after standalone temperature scaling on the first seed. Removing C02 from the R09 calibrated panel cost 17 hits, but C02+B8 itself got 382. This motivates a conditional test of complementarity. No claim of fresh validation follows from reusing Dev-50.

- `r06_split_sha256 = 2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00`. Official Dev-50 has 900 rows, 50 complete prompts × 18 labels, folds 0–4 of 10 prompts each. Exclude k (40 prompts, 720 training rows) or unordered {k,j} (30 prompts, 540 rows). No repeated or crossing prompt. P1 has 2,466 rows in 137 complete prompts. P2 has 767 rows in 69 incomplete prompts. Never fill missing cells.
- D2 supervised fits have 3,953 or 3,773 rows. In every fit recompute unit-sum weights t_n for label c, source s = official or combined external. Give each class 1/18 and split it by π_cs = (2/3,1/3) if both exist, else 1 on the existing source. Divide by that cell's count. Require all 18 classes. The R07 mean-one helper divided by the fit count gives this convention. Audit by class, source and fold. No fit uses excluded targets, including for preprocessing, calibration, support estimation, stopping or masking.
- Only the authorized projection, split and admission metadata, P1/P2, read-only frozen arrays and declared historical predictions enter the run. Keep full official training data, 100 Holdout, Lockbox, 925 quarantine and any new collections sealed. No acquisition, third-party downstream weights, backbone calls, paid services, platform actions, submission or automatic next round.

### Canonical axes

Use `src/whatsllm/schema.py` CANONICAL_LABELS, zero based. Group display order below differs from column order. The registry expands indices into exact labels.

| group | indices | labels |
|---|---|---|
| G0 Claude+GLM | 0,1,2,3,4,9,10 | claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5, glm-5.3, glm-5.3-flash |
| G1 Gemini | 5,6,7,8 | gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash |
| G2 GPT+Kimi+Qwen | 11,12,13,14,15,16,17 | gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra, kimi-k3, qwen3.8-max |

Retain the six R07 vendor families in order anthropic (0–4), google (5–8), zai (9–10), openai (11–15), moonshot (16), alibaba (17). Always report both taxonomies. Historical voter group names below have no label semantics.

### Archived member ledger

Paths below are project-relative. Local checks compared file bytes with the 13 leaf hashes in `research/NTL-R06A/artifacts/unified_blend_summary.json`, both R07 hashes in `research/NTL-R07/panel_eval_final/artifact_manifest.json` and adjacent manifests, and ten R08 fold hashes. Registry stores all paths and SHA-256 values. Historical metrics are pins from the archive, pending mandatory run-time replay.

| vote | identity | OOF sources in within-vote order |
|---|---|---|
| 1 | G1_lexical | `runs/NTL-R06/R06_D2_b03_p1p2_2to1/oof.parquet` |
| 2 | G2_modernbert | `runs/NTL-R06/R06_D2_modernbert_p1p2_2to1_l4/oof.parquet` · `runs/NTL-R06A/E1a_modernbert_large_d2_512/oof.parquet` · `runs/NTL-R06A/E1b_modernbert_large_h4_conf_512/oof.parquet` · `runs/NTL-R06A/E4_hier_margin/oof.parquet` · `runs/NTL-R06A/E5_span_uid_fusion/oof.parquet` |
| 3 | G3_deberta | `runs/NTL-R06A/E1c_deberta_v3_large_d2_512/oof.parquet` |
| 4 | G4_causal_lora | `runs/NTL-R06A/E2a_qwen3_4b_lora_d2_512/oof.parquet` |
| 5 | G5_uid90 | `runs/NTL-R06A/M7B_tri_90/oof_lr.parquet` · `runs/NTL-R06A/M7B_tri_90/oof_hgb.parquet` |
| 6 | G6_byte_ngram | `runs/NTL-R06A/M7C0_byte_C0/oof.parquet` |
| 7 | G7_gen_shared_trunk | `runs/NTL-R06A/M7C1_qwen3_1p7b_C1n_l40s/oof.parquet` · `runs/NTL-R06A/M7C2_qwen3_1p7b_discrim_l40s/oof.parquet` |
| 8 | C2 | `runs/NTL-R07/C/C2_patch_multiprototype_shrinkage/oof.parquet` |
| q_C | A2_ctrl_random_neg_supcon | `runs/NTL-R07/A2/A2_ctrl_random_neg_supcon/oof.parquet` |
| q_N | r08_10_n_whole_soft_nap | `runs/NTL-R08/attempt-00/oof/r08_10_n_whole_soft_nap/seed-20261207/fold-{k}.parquet` |

Code references below are relative to `src/whatsllm/experiments/`. Follow `r08/factorial.py` verify_archived_r07_replay and `r07/common.py` logpool_probs. Align by verified ID, prompt, label and held-out fold where supplied, in canonical columns. Apply _extract_probability_columns (FP64 clip at [1e−12,1], row normalize). Write C(p)=log clip(p,1e−12,1), LP=softmax(mean C). Pool **within** each of votes 1–7 first. Use the eight resulting members including C2 individually in overlays. Replaying a pooled B8 as one equally weighted voter changes the estimator. q_C is distinct from C2 and from R09-C02.

Require `r09/contracts.py` verify_r09_archived_anchors plus the additional Row06 overlay check. Validate all manifests (including auxiliary Row08/09 if using that helper), split and fold membership before reading predictions. Each R08 file has 180 unique rows with matching `fold-{k}.manifest.json`. Require 900/900 coverage and these exact hits.

| anchor | computation | hits | pinned LL where required |
|---|---|---:|---:|
| ref_7g | LP(1…7) | 371 | |
| ref_B8 | LP(1…8) | 384 | |
| ref_C9 | LP(1…8,q_C) | 406 | 1.6987145069241831 |
| r08_Row10_B8 | LP(1…8,q_N) | 411 | 1.6304149365639862 |
| r08_Row06_B8 | same ninth slot using `r08_06_f1_f2_no14b_learned` in the above seed directory pattern | 405 | |

LL absolute tolerance 1e−12, zero relative tolerance. Fail on mismatch. Freeze p0 to the positive Row10+B8 pool before any R10 intervention. No metric clipping inside mass-preserving algebra.

### Duplication audit

| precedent | reused idea and distinct test |
|---|---|
| `r07/track_b_experts.py` | B1 already preserves family mass and mixes conditional log odds with sparse/style and fused sibling fits. B2 already gates bounded GLM/Kimi binary shifts. H03 revisits B1. H02 changes taxonomy, carrier and private heads. P uses full within-group evidence with an explicit anchor penalty. |
| `r07/astra_sibling_adapter.py` | LoRA, flat logits plus zero-initialized family residuals bounded by 0.5 tanh and logsumexp restoration already implement mass conservation. H uses separate group representations on frozen features and a fixed historical mass. |
| `r07/astra_event_edges.py` | 24 oriented matched-prompt event contrasts with signed degree averaging and bounded residuals. Ignoring orientation, 10 GLM–Claude, 5 Kimi–GPT and 4 sibling edges overlap. Five Kimi–Claude edges drop out, 29 edges enter. P trains on individual class rows, includes unpaired P2, and couples absolute odds. |
| `r07/track_a1b_sparse_pccfe.py` | PC-CFE combines raw sparse CE with prompt-centered scores over present classes. R10 uses prompt structure for fold isolation, training scatter, edge uncertainty and clustered evaluation, with no prompt-centered CE or paired test input. |
| `r08/mixer.py`, `bounded.py` and `nested.py` | Uniform partitioned projections, whole Soft-NAP, symmetric exclusion reuse and lineage checks are inherited. Compression and controlled readouts are the changes. R08's nested C2/06/12 panel cannot supply the historical B8 lineage. |
| `r09/track_c_generative.py` and `track_d_convergence.py` | C02 uses prompt random effects and class/family covariance shrinkage, C05 jackknife directions, D04 learned gates with whole NAP. P02 pools discriminative slopes and shrinks graph evidence. S separates source coefficients, distinct from source weighting, covariance or a source scatter penalty. F03 tests joint pool calibration after the D04 temperature failure. |

## 2. One carrier for H/P/S

Verify `runs/NTL-R07/frozen_embeddings_v2/` on the authorized remote host before later use. This design uses the archived F3 audit and R08 fold digests, with no live cache access. Use `r09/contracts.py` verify_and_load_r07_cache and the pinned `research/NTL-R08/f3_layer_diagnostics.json`. Require `row_index.parquet` with exactly id, prompt_key, model, source_group, matching identities and order after reconciliation. These fields never enter z. Require finite lossless FP32 arrays of 4,133 rows in this order.

| file stem | layers | hidden | width |
|---|---|---:|---:|
| modernbert-large | 14,21,28 | 1024 | 9216 |
| deberta-v3-large | 12,18,24 | 1024 | 9216 |
| qwen3-8b-base | 18,27,36 | 4096 | 36864 |
| qwen3-14b-base | 20,30,40 | 5120 | 46080 |

1. Fit once per exclusion. Use stable ID order within official then P1 only (3,186 or 3,006 rows). P2 is transform-only here. Code e=k for an outer fit, e=5 min(k,j)+max(k,j)+1 for a pair. Cache keys include scope and full exclusion set because codes can collide across scopes. Preprocessing seed 20261207+e is shared across head seeds.
2. Use R08 `all_depths_diffs`. For each backbone, three depths × mean/std/CLS (encoder) or last (decoder). For each coordinate of each native block subtract fit mean, divide by population SD (R08 safe StandardScaler, constants scale 1). On nine concatenated standardized blocks fit **one** centered, unwhitened randomized PCA to 256 per backbone, using R08 defaults and pinned package versions. Project each centered block with its corresponding partition of that matrix. For each of six adjacent high-minus-low raw differences use its own fit scaler and the higher block's loading partition. Unit means division by max(norm,1e−8). Use transform_mixer_atoms and compose_uniform_carrier including FP32 atom storage, unit atoms and unit arithmetic mean per backbone. Concatenate four means into u of width 1,024. No masks or learned gates for z.
3. Apply R08 whole Soft-NAP arm 10. On complete fit prompts only, weight prompts proportional to 2 for official, 1 for P1 (this scatter convention differs from the supervised mass). For prompt mean h_p let μ=E h_p, δ_c=E(u_pc−h_p), P=Cov(h_p), B=mean_c δ_c δ_cᵀ and W=mean_c E[(u_pc−h_p−δ_c)(·)ᵀ], using normalized population moments. Source scatter off. Follow fit_bounded_operator including arm 12's rank limit from P projected off positive B directions (≤17), at most 32, eigenvalue threshold max(1e−12,1e−10 λmax) per matrix. Use that many leading **whole P** positive eigenvectors U. With p_i=U_iᵀP U_i, v_i=U_iᵀ(W+B)U_i, gains a_i=.75 p_i/(p_i+v_i+1e−6), take y=u−U diag(a)Uᵀ(u−μ). Rank zero is identity.
4. R10 adds a centered unwhitened FP64 full-SVD PCA on fit y to **d=296**, deterministic sign by largest absolute loading positive (first on ties). Divide all projected coordinates by one fit scalar sqrt(mean squared projected entry), fail if ≤1e−12. This preserves relative variances and fixes the L2 scale. Four first-stage loadings have 25,952,256 entries in total, final loadings 303,104, NAP basis ≤32,768. Zero gradient-trained carrier parameters. The dimension permits exact parameter matching below. Retaining high-variance directions may discard subtle author signal. No claim of measured SNR gain.

Every comparable H/P/S fit shares the same frozen z artifact and hash. S02 includes a separately identified full data-removal check below. Persist transforms and fit ID/prompt hashes. Independent inference consumes only one passage's frozen features and constants, plus single-passage anchor probabilities where specified. No prompt feature, test centering, batch statistics, clustering, quotas, neighbors or cross-row normalization. Require order, unrelated-row perturbation and isolated-row parity, and unchanged fit hashes after excluded-feature perturbation. No validation geometry or labels passed to fit callbacks.

## 3. H · private experts (40%)

For partition T with sizes m_g, set π_g=m_g/18. Fit router r=softmax(Rz+d_r) by L_group=−Σ t_n log r_g(n). For head g use L_g=−Σ_{n in g}(t_n/π_g) log s_g(y_n). Thus every local class has mass 1/m_g, and L_cond=Σ π_g L_g restores each row's t_n. Use L_group+L_cond for routed models. Never average three local losses equally or rebalance the router. For the main partition the **target masses** are 7/18,4/18,7/18. Predicted sample means need not equal these priors.

For each x define r0_g=Σ_{c in g}p0_c and s0_c=p0_c/r0_g. Standalone p_H,c=r_g s_g,c. A flat model supplies its own summed r and restricted, renormalized s. For each corresponding `_cond` output form

    s'_g = softmax_g((1−α) log s0_g + α log s_g)
    p_H_cond,c = r0_g s'_g,c                  α = 0.5

Use stable log-softmax. A normalized conditional sums to one, hence each group sum is exactly r0_g, α=0 recovers p0 and α=1 uses the private conditional alone. Singleton conditionals are identically one. For H03/H04 compute r0 and s0 on **their own partition**. Only H00/H01/H02 and joint guarantee G0/G1/G2 conservation. Mapped fine argmax may cross groups even at fixed summed masses.

**Frozen training.** For H and S use CPU FP64 full-batch Adam, lr .005 constant, betas (.9,.999), epsilon 1e−8, 100 epochs = 100 updates, final iterate, no dropout, no early stopping or decoupled decay. Add .005/2 times sum of squared matrix entries, excluding biases except as specified for S. Glorot uniform weights, zero biases, exact GELU. Reset torch generator for each model to seed+10e, base seeds 20261207 and 20261208. Draw router first then heads in partition order, U before W. H04 starts from the same tensors as H02. Average the two standalone probability vectors arithmetically for standalone reporting. For conditional reporting average the two s_g vectors arithmetically within each group **before** the fixed log blend. This removes router influence. Also save both individual seed results with their own conditionals. The mean defines the primary, never the better seed. Counts below include biases per seed and exclude frozen inputs.

| base ID | architecture and comparison | trainable |
|---|---|---:|
| R10-H00 | flat 296→49→18 GELU, L_flat=−Σ t_n log p_flat,y. Main capacity control. Also emit R10-H00_linear, one affine flat head for H01/S00 | 49×315+18 = 15,453 / linear 5,346 |
| R10-H01 | three-way linear router plus independent affine 7/4/7 heads | 21×297 = 6,237 |
| R10-H02 | linear router plus private h_g=GELU(U_g z+a_g), s_g=softmax(W_g h_g+b_g), widths 16/16/16 | 891 + 4,871 + 4,820 + 4,871 = 15,453 |
| R10-H03 | six-way linear router plus private GELU heads of widths 12/10/11/12/0/0 in vendor order. Singleton heads have no parameters | 1,782 + 2×3,629 + 3,014 + 3,291 = 15,345 |
| R10-H04 | H02 topology and update schedule on a seeded partition | 15,453 |
| R10-H_joint | H02 plus flat 48→18 from concatenated private h_g | 16,335 |

For width h and m outputs count h(297+m)+m. Router-free single-seed conditional paths use 5,346 / 14,562 / 13,563 / 14,562 parameters for H01–04 versus H00's 15,453. The two-seed conditional mixture bypasses both routers. H03 differs by 108 total parameters and is a family control. H00_cond, H01_cond, **R10-H02_cond**, H03_cond and H04_cond all use the same α. Report H00_linear_cond too. Compare H02_cond with p0 and all four matched conditional baselines. Attribute a group-specific advantage only if it beats H00_cond, H01_cond, H03_cond and H04_cond on hits with ΔLL ≤.02 against each. Report standalone differences separately.

H04 uses NumPy Generator(PCG64(20261207)).permutation(18) once, cut at 7 and 11. Preserve this head-local order across all fits and seeds, then scatter back to canonical columns.

    [8,9,6,16,1,10,13] | [4,11,0,7] | [2,15,3,12,17,14,5]

H_joint is budget-conditional. Minimize L_flat+L_group+L_cond plus the same penalty. The flat auxiliary loss backpropagates into all U_g. Report r s and its anchored conditional, with flat logits auxiliary only. Factoring a single flat distribution gives −log r−log s=−log p_flat identically. Here varying W_g alone changes L_cond while leaving flat logits unchanged. Test this with a nonconstant perturbation and verify gradients on U_g from both objectives.

## 4. P · anchored pair odds (30%)

Take all two-combinations within G0, G1, G2 in that order, lexicographic i<j in canonical columns. This gives 21+6+21=48 edges (registry lists each). In each group B has rows e_iᵀ−e_jᵀ. Positive logit favors i. Each pair uses only rows with label i or j and weights u_en=9 t_n, i.e. 1/2 per class and D2 source ratios within class. No prompt matching. Define D_e(f)=Σ u_en softplus(−y_en f(z_n)), signs +1 for i, −1 for j. Fit FP64 convex objectives by zero-start L-BFGS-B without bounds, history 20, max 500 iterations, gtol 1e−8, ftol 1e−13. Require successful finite termination and gradient infinity norm ≤1e−5. Clip predicted odds logits to [−8,8] after training. No post-hoc temperature.

For ℓ0=log s0_g solve the minimizer of ½||W^(1/2)(Bb−d)||² + η/2 ||b−ℓ0||²,

    (Bᵀ W B + η I)b* = Bᵀ W d + η ℓ0
    s_P = softmax_g(b*)                 p_P,c = r0_g s_P,c

η=1.0 and W_ee=1/(m−1) for m group members unless stated. Use FP64 Cholesky, no explicit inverse. For nonzero x the quadratic form is Σ W_e(x_i−x_j)²+||x||²>0. Require finite nonnegative weights and relative infinity residual ≤1e−10 (divide by max(1,||rhs||∞)). Missing edges have weight zero without degree inflation. Isolates retain their anchor logit, a wholly missing group copies p0. Record missingness and flag incomplete required fits ineligible. Numerical corruption fails the stage.

- **R10-P00** supplies d=Bℓ0 directly, **bypassing clipping**. Substitution and uniqueness give b*=ℓ0 even on a disconnected graph. Require max |p−p0| <1e−12, including extreme odds. Relabel vertices, permute rows and flip signs with orientation, undo permutation and require the same tolerance. Test zero edges, singleton, singular unanchored Laplacian, SPD, residuals, sign and mass. For a complete uniform graph the centered solution equals (Bᵀd/(m−1)+center(ℓ0))/(1+m/(m−1)). This exposes the relationship to signed incident averages.
- **R10-P01** independently minimizes D_e(w_eᵀz+b_e)+.10||w_e||²/2 for each edge. Balanced data keep intercepts finite. Total 48×297=14,256 parameters.

### R10-P02 · 6.3 Astra hypothesis

Test one combined change to P01, partial pooling with precision based on **excluded-prompt** edge evidence. A shared endpoint can stabilize rare directions, but high training agreement on a small class can be misleading. Measure uncertainty without p0, which lacks inner lineage.

    f_e(z) = (w_i−w_j+v_e)ᵀ z + b_e
    J = Σ_e D_e(f_e) + .10/2 Σ_g (m_g−1) Σ_{i in g} ||w_i||²
                      + .50/2 Σ_e ||v_e||²

Optimize jointly, 18×296+48×297=19,584 coefficients. Degree scaling charges shared vectors per incident comparison. Positive penalties fix the translation gauge (group mean w is zero at optimum). Residual slopes allow nontransitive odds. This is discriminative shrinkage, with no generative covariance or claim of an estimated Bayesian prior.

For each outer k train this predictor on k-excluded D2 and obtain four disjoint official inner predictions from the {k,j} fits, rebuilding z and slopes. Use each of the 40 inner validation prompts exactly once. No outer scores, archived OOF, or P2 pseudo-validation. Compute the following **per edge**.

1. Aggregate outer-training u_en by source-qualified prompt h into U_eh. Kish N_e=1/Σ_h U_eh². This counts correlated pairs as clusters. For each inner prompt h let X_eh be the mean of the two signed softplus losses using clipped predictions on its i and j rows. Require T=40 such values.
2. Let M_e=mean X_eh, SE_e=sqrt(Σ(X_eh−M_e)²/[T(T−1)]). Define R_e=N_e/(N_e+40) × clip(1−(M_e+SE_e)/log 2,0,1). The fixed one-SE penalty is a heuristic uncertainty discount because inner fits overlap. A no-skill or worse upper loss estimate contributes zero direct evidence.
3. Use W_ee=R_e/(m−1) with the same η, p0 and solver. No renormalization. Evidence attenuates toward p0 and is bounded by P01's weight. This limits direct propagation, while shared directions can still transmit noise. Log N,M,SE,R, saturation, unweighted and weighted cycle inconsistency (triangle d_ij+d_jk−d_ik, weighted RMS using products of three reliabilities, null if no positive triangle), and ||Bb*−d||.

For attribution emit zero-refit controls **R10-P02_uniform** (same pooled logits, P01 weights) and **R10-P02_mean** (replace R by its group mean, preserving total weight). Compare P02_uniform to P01 for sharing, P02 to P02_mean for placement, and P02 to P01 and H02_cond on identical folds, features, anchors and group masses. The latter compares systems with different capacities. Require P02 ≥5 net hits and strictly lower overall LL versus P01, lower LL versus P02_mean and P02_uniform, and at least as many hits as H02_cond with ΔLL ≤.02. Reject the combined claim on any miss. Claim sharing alone only on a P02_uniform LL gain over P01. All-zero or constant within-group weights cannot support a reliability-placement claim. Always show paired intervals, directional rescues and losses. No winning-control substitution.

**R10-P03.** Freeze parent P01. Let T be the three largest p0 classes globally (canonical index breaks ties), S_g=T∩g. For |S_g|≥2 solve only its induced edges with m=|S_g| and ℓ0 the log normalized restriction, returning exactly its original mass times the new softmax. Copy everything else bitwise. With no eligible set or if the final global argmax leaves T return the entire p0. Report eligible, no-op, escape and total fallback counts /900, proposal and accepted top-1 changes /900 and per eligible row, ranks, rescues and losses. Test the guard with a synthetic proposal. With exact arithmetic the average inside T already dominates every outside probability.

**R10-P04** is a budget-conditional P01 gate. Accept full P01 only when log(p0_top1/p0_top2)<log 2, including ties, else copy p0. Log acceptance and rerank rates. Never select the parent or tune this threshold on Dev.

## 5. F · fusion and nested calibration (15%)

**R10-F01** uses the member ledger directly. Set D=Σ_{i=1}^8 C(b_i), c=C(q_C), n=C(q_N). Return softmax((D+.5c+.5n)/9). For C9 and p0 the corresponding log probabilities are (D+c)/9 and (D+n)/9 up to row constants. Averaging cancels those constants after softmax, proving equivalence to their normalized geometric mean. The identity uses identical leaf clipping and **no intermediate re-clipping**. As an additional check, normalized member rows have clipped sums ≤1+18×10⁻¹². By Hölder, each nine-way pool normalizer is at most this value, so each pooled probability is ≥10⁻¹²/(1+18×10⁻¹²). Re-clipping can only lift entries already at that numerical floor by ≤1.8×10⁻²³ each (exact arithmetic). Require FP64 maximum probability discrepancy <1e−12 against both direct and historical clipped geometric paths at replay. Never silently change the clip order. **R10-F02** tests equal unique-voter weights, softmax((D+c+n)/10). Both are fixed, zero-fit, separately compared to p0 and each other.

### R10-F03 · a clean three-voter question

Full historical B8 has no verified double-excluded lineage. A prediction for j in a sliced 900-row OOF can depend on k through training. **Never** use it for inner fitting, even as an anchor feature. No archived probability is a panel ancestor. For each exclusion train exactly these fresh voters, using the code e in section 2.

1. N = R08 Row10 standalone from `r08/bounded.py` arm 10 and `r08/mixer.py` on the original 1,024 dimensions before R10 compression. Uniform gates, atom dropout .10 in training, whole NAP, 623,826-parameter readout, dropout .25, .65 D2 CE + .35 random-negative SupCon (temperature .12). AdamW .0015, decay .02, cosine 45 epochs, batch 144, discard tail below 32, gradient clip 2. Seed 20261207+e for prep and 20261207+10e for head and masks. Keep held-out geometry separate from fitting.
2. C = R09-C02 from `r09/track_c_generative.py` fit_track_c_projection, estimate_random_effects_moments, fit_track_c_model and predict_track_c_model. Seed 20261207+e. Uniform FP64 carrier and fit-only centered unwhitened 48-D PCA, complete prompt effects with intact pairing, D2 means, registered P2 diagonal update, covariance P + .75 W_star + .25 diag(clipped class/family diagonal). No C05, mixture or selection.
3. H = R10-H02 standalone two-seed arithmetic mean, no p0. Use the exact same fit hashes as H for outer predictions. Reuse carrier artifacts only for identical recipes, row order, seed, version and exclusion hashes.

Define a=softmax((log clip(N,1e−12,1)+log clip(H,1e−12,1))/2), q=C02 probabilities. Let x=log a, y=log clip(q,1e−12,1). Use the two discriminative voters as the anchor and test incremental generative evidence. No inference about a full B8 refit is licensed.

    p_AB = softmax(A x + B y)
    minimize mean_inner[logsumexp(A x + B y) − A x_true − B y_true]
             + .05 ((A−1)² + B²)
    .5 ≤ A ≤ 1.5,   0 ≤ B ≤ .25

Per k, concatenate 4×180 directed inner predictions on j≠k. Use equal row weights. The Hessian is the mean softmax covariance of the two features plus .1 I, strictly positive. Fit FP64 bounded L-BFGS-B from (1,0), max 500, ftol 1e−14, projected gradient ≤1e−7. Refit **R10-F03_B0** with B=0 and identical penalty, and evaluate **R10-F03_fixed** at (1,0). Apply frozen coefficients to k-excluded fresh outer predictions only. Log coefficients, boundary flags, inner objective, per-fold and pooled out-of-fold LL. Reject complementarity unless pooled outer LL strictly improves on both controls. Report hits and ΔLL versus p0 independently.

For each voter require 5 outer and 10 unordered pair fits, yielding 20 directed slices, 180 rows each (45 voter fits and 60 directed voter slices overall, H has two seed children per fit). No k or j in any pair fit ancestor, no k in any calibration or outer fit ancestor. Score both held-out folds separately with the one pair fit. Use a **ProvenanceDAG** adapted to the actual roster, not the hard-coded R08 voter list. Bind each cache, scaler, PCA, scatter, model, prediction, directed slice, calibrator and output to scope, exclusions, parents, exact fit ID and prompt digests, target IDs, payload, config, seed and code hashes. Verify against authoritative fold sets and allowed external IDs, recompute hashes and ancestry before calibration and publication. Reject missing/extra nodes, cycles, aliases, stale parents, fold overlap, swapped directions, duplicates, incomplete coverage and foreign OOF. Evaluation labels are terminal only. Pair reliability in P02 follows the same exclusion proof.

## 6. S · domain transfer and length (15%)

Use H's affine CE recipe, same seed pairing, training steps and z. Write Z=[z,1]. One 18×297 matrix has 5,346 entries.

- **R10-S00** is the exact R10-H00_linear D2 artifact. **R10-S01** follows Daumé III (ACL 2007) feature augmentation [z,z,0] or [z,0,z], extending each active block by its bias. Logits (M+D_s)Z use shared M and private D_official or D_external (P1/P2 together). Use H penalty for M, .05/2 times squared Frobenius norms of both private matrices including offsets, private initialization zero. Always deploy (M+D_official)Z. No test domain detection. Total 16,038.
- **R10-S00_cap** fits the same 16,038 parameters on pooled D2 with sham domain assignments. For each class in canonical order, permute the actual source indicator vector over that class's stable ID-sorted rows once with one PCG64(20261207+e) stream, preserving counts. Keep true t_n unchanged. Same private penalty and fixed first branch for inference. Log weighted branch masses, which can differ from genuine routing. This placebo matches parameterization and updates, without an intentional correspondence to source. Compare to both S00 and S01.
- **R10-S02** is the identical single affine model trained on official only, 1/18 per class, using the identical frozen z for the matched **head-only** contrast. Its representation still contains P1 information. Also require **R10-S02_full** for the end-to-end official-only check. Rebuild the exact section 2 algorithm with only official training rows for every moment, PCA and NAP, equal prompt weights, no P1/P2 anywhere. This separate data-removal audit necessarily changes fitted transforms. Compare S00−S02 for supervised transfer, S00−S02_full for total transfer. Claim mitigation only if pooled transfer loses hits against S02 and S01 improves hits over both pooled controls at ΔLL ≤.02 versus each. Show remaining gap to both official controls.
- **S2** is descriptive for all predictors. Count Unicode code points of the unchanged passage. Per outer fit compute official-training-only 25/50/75 percentiles (NumPy linear), assign ties to the lower bin, log cutoffs, counts, hits, accuracy, LL, confidence, group and family errors and paired rescues/losses per bin. Empty cells are null. No global cuts. **R10-S03**, a derived output with no extra fit, budget only, uses softmax(log p_S01 × τ), τ=.9 in Q1 and 1 otherwise. This bounded softening tests LL only, with unchanged argmax. No threshold search.

## 7. Evaluation freeze and execution boundary

**Metrics.** Use `r09/evaluate.py` canonicalize_probability_matrix once for metric evaluation (FP64 floor 1e−12, normalize and repair residual floor at largest pivot), following shape, nonnegative, finite, unit-sum and coverage checks. Test conservation before metric flooring with maximum absolute drift <1e−12. Canonical-first ties throughout. Each outer row occurs once. Report exact hits, BA-18=mean class recall=hits/900 on this balanced design, natural-log mean NLL (LL), macro F1, per-class n/hits/recall, 18×18 confusion, fold metrics and seed spread. Include each historical reference, individual seeds, frozen means, standalone, conditional, gate, placebo and calibration controls. No extra overlays.

For each taxonomy T report mapped accuracy mean[ T(argmax p)=T(y) ], sum-probability accuracy mean[ argmax_g Σ_{c∈g}p_c=T(y) ], both confusion matrices and both macro recalls (unweighted mean of group recalls). Include explicit 3-group macro recall for summed decisions and historical six-family mapped accuracy. Report direct router accuracy separately. Oracle within-group accuracy counts argmax restricted to the **true** group over **all 900 rows** (350/200/350 denominators for per-group results), never only correct routes. Report within-group fine errors, cross-group errors, conditional NLL and group NLL decomposition, group mass drift, seed disagreement, per-fold changes, rescues/losses, GLM↔Claude, Gemini 3.8↔3.7, Terra↔other GPT, Kimi↔GPT and Qwen↔GPT. Per edge include support, binary accuracy and LL on its 100 true endpoint rows, directional confusion and clipping. Pair/gate tables include no-op and fallback reasons.

**Paired inference.** Freeze one 2,000×50 int64 table from NumPy Generator(PCG64(20261207)).integers(0,50,size=(2000,50),dtype=int64) on lexically sorted prompt IDs. Resample complete 18-row clusters with replacement using identical draws for all contrasts. Candidate minus reference prompt hits summed as int64, then divide by 900 for BA. Average per-prompt FP64 LL differences. Report linear percentile 2.5/97.5% intervals for hits, BA and LL plus positive/zero/negative fractions, exact zero self contrasts and draw hash. Run every predictor against p0 and all named mechanism controls. No seed-as-sample inference.

**Decisions.** Practical requires ≥420 hits (≥+9 vs 411) and ΔLL ≤+0.02. Strong requires ≥423, the same LL ceiling and strictly positive paired 95% ΔBA lower bound against p0. Failures, missing folds or invalid provenance cannot promote. Apply gates descriptively to secondary/exploratory arms without replacing the primary or claiming multiplicity-adjusted evidence. A miss retains p0. All decisions are local research only, subject to independent review.

### Future CPU plan

No local training or batch extraction. Only a later authorized isolated remote run on the 8×L40 host in the designated WLLM project tree, detached, with **zero GPUs for core** and ≤16 aggregate CPU threads across workers and BLAS/OpenMP/Torch pools. One fit at a time, inter-op 1, no nested fan-out. No remote deletion or overwrite, environment modification, third-party process intervention or device resets. Spend $0.00. No competition action. Restrict future writes to the R10 module/test paths below, `runs/NTL-R10/` and `research/NTL-R10/`.

`research/NTL-R09/resource_ledger.json` reports 970.09 s CPU16 for C and 4,289.75 s for D with different workloads. These are scale references only. Plan serial minutes before buffer as follows.

| work | minutes |
|---|---:|
| replay, guards, hashes | 5–10 |
| shared z, 5 outer + 10 pair | 25–60 |
| H/S and P, including 15 pooled edge fits | 15–45 |
| fresh N and C, H pair children, F03 and lineage | 40–100 |
| evaluation and integrity checks | 10–25 |

95–240 minutes ×1.4 ≈2.2–5.6 h in an 8–10 h window. Measure one full outer fit and one pair case per distinct workload without score feedback, including I/O, peak RSS and CPU counts. Charge pilots once, reuse verified outputs. Forecast elapsed + 1.4×Σ(remaining count × measured time per unit), reserving at least 30 min for final verification. If forecast exceeds six hours, drop optional work in order S03, P04, H_joint, then stop at a safe boundary and flag incomplete if core cannot fit. Decide conditional launches from time only before scores. Never shorten a fold or refit from outer feedback.

A separate optional feasibility check only after core evaluation and real H01_cond or H02_cond signal (practical gate plus positive hits vs H00_cond) may repeat the same fold-0 H01/H02 pair, seed 20261207, ≤15 min for timing/parity only. No endpoint change. Only physical GPU 0/1/2, one explicitly bound, after fresh nvidia-smi inventory and --query-compute-apps UUID match, <2,000 MiB and no competing process ≥500 MiB. Reject unknown status. Monitor continuously and on contention save and exit only this task. Otherwise skip GPU entirely.

### Six atomic implementation and test units

All paths in the first column are under `src/whatsllm/experiments/r10/`. These are planned interfaces only.

| unit | suite | acceptance evidence |
|---|---|---|
| 1 · `contracts.py` | `tests/test_r10_contracts.py` | group and split bijection, admission, archive replay, cache identity, fit-only z, perturbation, single-row parity, CPU/GPU denial, immutable manifests and redaction |
| 2 · `track_h_experts.py` | `tests/test_r10_h_experts.py` | H00–04, joint, D2 mass, parameter counts, seed and step equality, singleton and α endpoints, p_H and p_H_cond, group diagnostics |
| 3 · `track_p_coupling.py` | `tests/test_r10_p_coupling.py` | 48 signs, P00–04, gradient checks, reliability lineage and limits, Cholesky residual, parity, permutation, missing edges, strict Top-3 and boundary gate |
| 4 · `track_f_fusion.py` | `tests/test_r10_f_fusion.py` | F01 clip parity and uniqueness, F02 weights, fresh voters, F03 bounds/KKT, both controls, corrupt DAG rejection |
| 5 · `track_s_domain.py` | `tests/test_r10_s_domain.py` | S00/cap/01/02, full removal, source masks, official inference, private zero limit, train-only quartiles, S03 |
| 6 · `evaluate.py` and `run.py` | `tests/test_r10_evaluate.py` | exact metrics, self ties, prompt draws, threshold boundaries, staged resume, incomplete and corrupt runs, every output schema |

Stage order `preflight → replay → carrier → H → P → S → F → evaluate → seal`. Validate both freeze hashes, inputs, package versions and implementation snapshot, run synthetic tests and blind pilots before any new scoring. Keep outer scores inaccessible until all planned predictions are sealed. CLI `--skip-completed` accepts only fully verified immutable stage manifests matching input, exclusion, recipe, source, backend, seed and parent hashes. New attempt directory on partial or failed stages. Never delete, truncate or replace prior files.

Validate all read/write roles and path components **before** opening or hashing, reject absolute paths, traversal, symlinks, unknown suffixes and arbitrary object deserialization. Use numeric NPY/NPZ with allow_pickle=False, Parquet, CSV and JSON only. No pickle/joblib. Per-attempt SHA-256 manifests cover model arrays, split-level probabilities, fit IDs as digests, data/code/environment pins, stages and resource ledger. Only relative POSIX paths. Recursively reject home paths, host identifiers, accounts, addresses, secrets and raw passages including exception strings. All artifacts inherit both scope stamps directly or via bound sidecars.

Emit `metrics.csv`, `per_fold.csv`, `per_class.csv`, `paired_bootstrap.csv`, `aggregate_confusion.json`, `group_confusion.json`, `pair_diagnostics.json`, `rerank_diagnostics.json`, `length_diagnostics.json`, `capacity_audit.json`, `mechanism_ablation.json`, `nested_calibration.json`, `provenance_dag.json`, `resource_ledger.json`, `oof_inventory.json`, `report.json`, `CANDIDATES.json` and `failure_report.md`. Record skipped arms with reason, no imputed scores. Seal after independent replay and redaction checks. Stop at R10.
