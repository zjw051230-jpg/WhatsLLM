# NTL-R12 scientific sign-off

**SIGNED_WAITING_A400 · 2026-12-13 · LOCAL_RESEARCH_ONLY · NOT_SUBMISSION_CLEARED**

**Design signed. Execution blocked.** Current session metadata verified `gpt-6.3-astra` with `high` effort. The only primary endpoint is **BA18(P) − BA18(R)** on 900 Dev50 out-of-fold rows. No fitting, acquisition, remote activity or spend occurred. No performance claim is available.

[EXPERIMENT_REGISTRY.json](EXPERIMENT_REGISTRY.json) scientific-config SHA-256  
`e697cb316efb4c540383a90deaf2c8a536266619abcb82d71c8c87aa049dc6e2`

The signed original stays fixed. On a runtime copy, only `a400_manifest_sha256`, `a400_snapshot_sha256`, `a400_source_folds_sha256` and `execution_lock_sha256` may change once from null to verified digests. Reject any key-set change. Omit those four top-level keys and the self-digest, then hash UTF-8 Python `json.dumps(obj, sort_keys=True, separators=(',',':'), ensure_ascii=False, allow_nan=False)` without a newline. The allowlist, signing status, gates and extensions remain covered. Record execution transitions separately.

## Admission decision

[Preflight](PREFLIGHT_A400_AUDIT.json) found **0/400 complete prompts**, 400 distinct IDs and prompt hashes, and 400 nonempty missing-model lists. The 2,043 gaps imply 5,157 populated cells. **Zero rows qualify** in complete groups.

| Family | Missing responses by model | Total |
|---|---|---:|
| Claude | Fable 5, Opus 4.6, Opus 4.8 and Sonnet 5 each 400, Opus 5 missing 393 | 1,993 |
| Gemini | 3.1 Pro Preview 21, 3.6 Flash 22, 3.7 Flash 3, 3.8 Flash 2 | 48 |
| GPT | 5.6 Sol 1, 5.6 Terra 1 | 2 |

The audit reports zero exact Dev50 prompt or response overlaps and zero internal duplicate responses. Require the same 400 prompts, each with 18 distinct verified versions and successful nonempty responses, 7,200 unique cells and no outstanding gaps. Require provenance, route and license review, cluster exclusions, protected-set isolation certified upstream, Controller approval and a hash-bound manifest. **399/400 still waits.** No substitution or partial admission. The incomplete CSV hash identifies audit evidence only.

## R11B comparison and rationale

The R11B ZIP matched its sidecar and all 16 members matched `SHA256SUMS`. Dev50 and R06 fingerprints matched the frozen manifest. Model pins come from [preflight telemetry](PREFLIGHT_MODELS_TELEMETRY.json). Reverify safe model files and tokenizers before use. No weights were loaded here.

| R11B reference | R12 decision | Scientific reason |
|---|---|---|
| 07 §1, 08 §§1–2 | Unchanged candidate 1. Dev50 40/10 prompt split per fold plus all 400 external training prompts. Total loss mass 1:2. Candidates 2–3 stay closed. | Matched capacity and data isolate joint centering and temperature projection. |
| 08 §2, 09 B–C | Unchanged D and 360M reader, causal shift, FP32 log-softmax then full-vocabulary FP64 moments, 107+256 features, 1,000-step FISTA. Pin BOS=EOS=0, file and projection hashes. | Fix token alignment and replay. A final gradient norm above 1e−4 invalidates the required fit. |
| 08 §§2–3 | Unchanged six outputs, 10 D and 25 deterministic M main fits. Separate source check adds 10 D and 10 M fits. Specify largest-cluster-first balancing, deterministic ties, fixed-denominator partial batches and rounded-up warmup. | Keep clusters intact if folds differ from 80 external prompts. Prevent in-sample external scoring. |
| 08 §§4–5, 09 C–D | Same arithmetic blends and two-seed probability mean. Freeze R10 sorted string prompt order and draw hash. Make all six resource criteria jointly binding for R12. | Prevent seed duplication, threshold selection and replacement by historical 411/420/423 counts. |
| 08 §1, 09 A | Proposal becomes a signed design with four runtime digest slots. Admission remains closed. | Separate scientific choices from evidence that can only exist at execution. |
| 09 scope | Add E1 and E2 only in isolated research namespaces. | Test reader dependence and higher moments without expanding the primary comparison. |

**Decision rule.** Require net ≥9, positive net for each seed, ≥4 nonnegative folds, ΔLL ≤0.02, paired 95% BA lower bound strictly above zero and P hits ≥D hits. Use 2,000 paired resamples of 50 whole prompts, PCG64(20261207), linear quantiles. A positive estimate spanning zero is inconclusive. The interval conditions on fixed predictions. A source-domain upper bound below zero stops expansion. Neither source scores nor ablations can rescue a failed gate. Claim temperature, alignment or interaction benefit only if P beats C, S or Z respectively.

## Secondary experiments only

**E1 · EXPLORATORY_DEV50_ONLY_PRE_A400.** Independently fit the five M heads over five Dev50 folds for each cached, verified 360M and 1.7B base reader. Check zero conditional mean and temperature covariance on synthetic examples. Report paired P−R gains and their difference across readers. GO only if both readers beat all four controls by hits, beat R in ≥3 folds and do not worsen LL against R. Missing verified assets leave the comparison inconclusive.

**E2 · EXPLORATORY_DEV50_ONLY_SECOND_MOMENT.** The championship review counts 207 historical truths outside p0’s top three. R11A shows that second moments can also erase distinctions. Test a centered, temperature-projected squared residual added to the 360M first-order head against that head alone and a same-size shifted control. GO requires more hits than both, wins over the base in ≥3 folds, no LL increase and more recoveries from outside the base top three than reverse losses. Count all 18 classes, including cross-vendor costs. No p0 rows enter either pilot.

Both designs await separate execution approval. Each uses only Dev50 with independent caches, fits, scores and reports. Any missed screen means NO-GO. GO permits a future replication proposal only. Repeated Dev50 use supplies no independent confirmation. Neither outcome changes the signed experiment or its timing.
