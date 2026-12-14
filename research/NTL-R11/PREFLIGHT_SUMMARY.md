# NTL-R11 Preflight Summary

Scope: requested §§0–3, §6 and the explicitly needed §4.1 loss formula. Read-only checks; no fitting, training, protected-data reads, remote writes, or spend.

## Versions and hashes

| Artifact | Observed SHA-256 | Result |
|---|---|---|
| NTL-R11 goal document | `db278a0976093ddd35c43ee19f952179103782094aa1065d2224c13b8f3cef38` | Read |
| R10 research bundle | `2a44c56a209cb71c2a0f4b3574c0b8c56929337320f80127fe91d59bd85a1a79` | Match |
| R06 split assignments | `2a9c9c6828d2c80d7a0b36a823b512304c79cd9ce66e872fa3b52efef9a15f00` | Match |
| Dev-50 projection | `9f2444495407d019be8881f3b6fd33e87a1d88b9e9f48f518e8c43dee9e3ad2f` | Match to manifest |
| D2 P1 / P2 files | `e03e9d9e…ccc12b` / `6318d497…93af1` | Both match admission manifest |
| Remote DeBERTa config / weights | Not obtained | SSH blocked before connection |

## Data and replay

- Frozen Dev-50: 900 rows, 50 prompts, 18 labels, five folds; each outer fit has 720 official rows. Split hash matches the requested pin.
- D2 manifest: P1 2,466 rows / 137 prompts; P2 767 / 69; external total 3,233. Outer fit = 3,953 rows; double-excluded fit = 3,773 rows (540 official + 3,233 external). Counts reconcile.
- D2 asset digests: P1 `e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b`; P2 `6318d497b96987c4efa6daffb7e5848205aa980c6af57a5a0c31d52f19d93af1`.
- Canonical `schema.py` order (0–17): claude-fable-5, claude-opus-4-6, claude-opus-4-8, claude-opus-5, claude-sonnet-5, gemini-3.1-pro-preview, gemini-3.6-flash, gemini-3.7-flash, gemini-3.8-flash, glm-5.3, glm-5.3-flash, gpt-5.5, gpt-5.6-luna, gpt-5.6-sol, gpt-5.6-terra, gpt-6-astra, kimi-k3, qwen3.8-max.

| OOF predictor (seed 20261207) | Hits | Log loss | Max FP64 diff |
|---|---:|---:|---:|
| p0 / `r08_Row10_B8` | 411 | 1.6304149365639862 | 0.0* |
| C9 / `ref_C9` | 406 | 1.6987145069241831 | 0.0* |
| `R10-P02` | 399 | 1.6129217470923838 | 0.0* |
| `R10-F02` | 403 | 1.5987309106832999 | 0.0* |

*Existing R10 Sol audit independently recalculated 560 metrics from 350 raw OOF Parquets and reports max absolute FP64 discrepancy 0.0, covering these predictors. This preflight found five local fold files per predictor but could not repeat the Parquet replay: no installed local PyArrow, and remote SSH returned sandbox “Operation not permitted”.

## R10 precedent evidence

- P02 is 12 hits below p0 but improves log loss by 0.017493; F02 is 8 hits below p0 and improves log loss by 0.031684. They remain probability-quality evidence, not BA promotions.
- H02 conditional routing scored 384 versus p0 411 and lost to its matched controls; no R10 routing result is a reason to assume the R11 pair mechanism works.
- Sol final review sign-off is PASS (0 HIGH / 0 MEDIUM / 0 LOW). R11 primary remains the registered M+p0 comparison.

## R07 precedent and cache verdict

- R07 `pccfe_sparse_loss_and_grad`: `(1−β) CE(raw) + β CE_PC + 0.5·l2·||W||²`; `CE_PC` centers each present class score over rows within a prompt, then applies multinomial CE. R11 uses `CE + 0.25·A_t`, where `A_t` is 48 weighted within-group pair swaps, `softplus(−Δ/τ)`, `τ=1`.
- Exact two-row/two-class relation: centered PC-CFE sees margin `Δ/2`, so its logistic term is `softplus(−Δ/2)`; it equals the swap term at `τ=2` (or after doubling the centered margin). The full losses differ: 18-way prompt CE plus raw CE/L2 versus pairwise swaps; R07 retains a global class bias after centering while R11 swap differences cancel it.
- R07 DeBERTa LoRA is a custom PyTorch adapter: rank 8 / alpha 16, query/value in top 8 blocks, max length 384, final-layer mean + CLS head. R11 requests blocks 12–23 and max 512.
- R07 frozen extractor uses max length 512 but caches mean/std/CLS at layers 12/18/24 (9,216-D) under the attention mask; R11 requests last-layer mean+std only (2,048-D) with special-token exclusion. Local cache manifest contains only Qwen3-14B, no DeBERTa entry. **Verdict: incompatible; one fresh R11 frozen feature-extraction sweep is needed for F/FM.** Remote cache presence remains unknown.

## Remote readiness and resource tier

- GPU 0/1/2/5 UUID, free VRAM, and compute-process checks: **unknown**. Direct SSH via the configured entry was blocked by the sandbox; no GPU was queried. GPUs 3/4/6/7 were not queried or used.
- Remote DeBERTa tokenizer/config/weight integrity and SHA-256: **unverified**. Remote Python, torch, BF16, transformers, peft, disk and RAM: **unknown**.
- Recommended tier after a live read-only availability check: L40 46-GB class, one job per eligible idle GPU among 0/1/2/5, CPU cap 16 threads. No dispatch until telemetry confirms <2,000 MiB and no competing compute process. Spend remains $0.00.
- Optional branch N double-excluded artifacts (`fresh_R08_Row10_standalone`, `fresh_R09-C02`): absent locally; remote status unknown.

## Reusable code inventory

- `r10/contracts.py`: `compute_d2_class_weights`, `d2_fit_weights`, `verify_split_and_admission_r10`, `fit_fold_safe_carrier`, `transform_carrier`, `load_archived_anchor_replay`, `verify_and_load_r07_cache`, `configure_cpu_threads`, `check_gpu_safety`.
- `r10/track_p_coupling.py`: `fit_p01`, `fit_p02_shared_residual`, `fit_p02`, `orient_pair_log_odds`, `build_incidence_matrix`, `solve_anchored_group_coupling`, `couple_probabilities`, `apply_p00/p01/p03/p04`, `align_anchor_probabilities`, `make_oof_frame(s)`, `triangle_cycle_diagnostics`.
- `r10/track_f_fusion.py`: `equal_log_pool`, `fit_joint_ab`, `fit_temperature_a`, `calibrate_logits`, `canonical_oof_frame`, `verify_r10_provenance_dag`, `run_fresh_nested_panel`.

## Conflicts and blockers

- No local data-contract or code-reuse conflict found. Remote telemetry/cache checks and a fresh raw-OOF replay are blocked as described above; N artifacts are not locally reusable. No protected corpus, AnyRouter material, or remote paths/secrets were included in this summary.
