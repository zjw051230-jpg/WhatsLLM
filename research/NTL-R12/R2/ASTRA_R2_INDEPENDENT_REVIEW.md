# NTL-R12-R2 · Round 4 final independent verification

**PASS · 0 HIGH / 0 MEDIUM / 0 LOW** · Astra · LOCAL_RESEARCH_ONLY · NOT_SUBMISSION_CLEARED

The Round 3 overwrite no longer reproduces. Both entrypoints rejected all 16 export cases before reservation. Lock B's report remained byte-identical and readable from cache after every attempt against the populated ledger.

| Axis | Verdict | Evidence |
|---|---|---|
| Engineering | **PASS** | All 12 findings resolved in the isolated R2 copy. 73/73 tests passed. |
| Data readiness | **WAITING_A400** | 0/400 complete prompts admitted, zero external rows admitted. |
| Production permission | **NOT_AUTHORIZED** | The signed design grants no execution, acquisition, promotion or submission authority. |

The R2 attachment ZIP remains **UNKNOWN**. It was absent on disk and never applied. The [independent diff](ASTRA_R2_INDEPENDENT_DIFF.json) includes all receipt fields, individual path checks and the input hash inventory.

## M2 · Export destination and ledger separation

In the isolated `run_r12.py`, lines 1663–1674 reject a raw `..` component and use `os.path.realpath` for both paths. Lines 1689–1783 check existing ancestors, file identity, resolved containment and case-folded containment for future paths. The CLI checks the canonical destination against the R2 root before reading evidence (2905–2918) and forwards it at 3066–3070.

The evaluator validates the path at 1913, before opening either bundle. The same `report_file` goes to the cache branch at 2206–2218 and the fresh branch at 2289–2292. Both publish via `_copy_authoritative_report` (1815–1820). The JSON writer uses the supplied canonical path for staging and publication. A permitted directory link confirmed this destination on both fresh and cached writes.

**Suite coverage.** In `tests/test_r12_r1_e2e.py`, lines 1005–1054 cover direct overlap and simulated case aliases. Lines 1056–1142 create a valid B report and test two linked-parent layouts with A's separate ledger present and absent. Each checks A's reservation and join count, B's bytes, cached equality and zero further joins. Lines 1143–1159 test CLI rejection before evidence access.

**Independent coverage.** I used one shared ledger for distinct execution locks, with native case behavior confirmed by file identity. Each of eight layouts ran with the ledger absent and present, through both the evaluator and CLI. This also tests links without a literal parent component, including a dangling link to a future ledger.

| Export layout | Cases | Evaluator / CLI rejections | Reservation calls / label joins | Successful B cache reads |
|---|---:|---:|---:|---:|
| Direct or case-swapped ledger | 4 | 4 / 4 | 0 / 0 | 2 |
| Directory link, case-swapped link target or linked ancestor | 6 | 6 / 6 | 0 / 0 | 3 |
| Plain parent, ledger-child link plus parent or sibling link plus parent | 6 | 6 / 6 | 0 / 0 | 3 |
| **Total** | **16** | **16 / 16** | **0 / 0** | **8** |

The absent ledger stayed absent in all eight cases. The populated ledger retained only B's original reservation. Each cache read reproduced the original bytes and joined zero labels. B's initial synthetic score joined once. These checks used temporary directories and stable filesystem links.

## Independent statistical comparison

The standalone reference used NumPy and the standard library without importing project modules. **1,996 of 2,018 fields matched exactly.** Only 22 LL values or endpoints differed, by at most **2.4424906541753444e-15**. No fields were missing or extra. All discrete decisions, vectors, digests, BA, Macro-F1 and recall intervals matched exactly. The diff distinguishes computed values, fixture metadata, suite observations, replay and published telemetry.

| Boundary order | Wins / ties / losses | 95% BA interval (pp) | Decision |
|---|---:|---|---|
| Canonical integer ranks | 1927 / 28 / 45 | [0.000000, 1.891667] | **INCONCLUSIVE** |
| Legacy decimal strings | 1952 / 17 / 31 | [0.111111, 2.000000] | False DEV_GAIN |

Rebuilding both 50-element vectors from the fixture gave 15 rescues, six harms, 29 unchanged prompts and net +9. Original fold totals were [0, 0, 1, 4, 4]. The canonical lower endpoint is exactly zero, so the strict positive gate fails. Both ordered identity hashes, both vector hashes and the shared draw hash matched.

| P minus R | Prompts | Integer BA 95% CI | LL 95% CI | Macro-F1 95% CI | Max absolute difference |
|---|---:|---|---|---|---:|
| Main | 50 | [0.09444444, 0.30222222] | [−0.51624483, −0.16132651] | [0.17229183, 0.46025854] | 1.88738e-15 |
| Source official | 50 | [0.09444444, 0.30222222] | [−0.51624483, −0.16132651] | [0.17229183, 0.46025854] | 2.44249e-15 |
| Source external | 400 | [0.15347222, 0.22666667] | [−0.38718362, −0.26215558] | [0.26503315, 0.36719057] | 1.22125e-15 |

Each domain used fresh PCG64(20261207), 2,000 paired whole-prompt draws and linear quantiles. Sorted singleton hashes and least-loaded folds reproduced the external allocation. For each draw, prompt multiplicities determined both confusion matrices. Their trace difference equalled the sampled integer net. Row and column totals gave Macro-F1, mean recall gave BA, and all 54 class intervals matched. Class 0 gave [0, 0]. Each remaining class gave [0.1, 0.32] for both official domains and [0.1625, 0.24] externally.

For the balanced synthetic indicator matrix, the stationary margin solves `0.01 m = (18/17)² × 17/(exp(m)+17)`. Bisection gave 5.7507182325032 and correct-class probability 0.9487050132964993. The blended LL difference per draw equals −1.6132650913996143 times its fold-zero fraction. Both seed reports, all 55 weight records and both weighted Gram bounds were checked.

## Suite and telemetry

The requested isolated command ran **73/73** in 29.867 seconds with zero errors, failures or skips. Before and after, the receipt SHA-256 was `70b72c5e51560e29d0e39b78b96ca8c0f8a8d6b9bdd48721c53f31c66f6554e5`. The receipt generator was never invoked. A separate in-memory full-shape replay matched every non-timing value, including both bundle digests and the report digest.

| FP64 synthetic matrix | Lmax | Final gradient norm | Published seconds | Separate replay seconds |
|---|---:|---:|---:|---:|
| 7,920 × 363 | 0.5394117647058211 | 1.5375629505359364e-16 | 2.878998208005214 | 3.086279374998412 |
| 6,480 × 363 | 0.5394117647058166 | 1.5488120463700523e-16 | 2.5842753340111813 | 2.525613334000809 |

Both published rows match `R2_ENGINEERING_REVIEW.md` exactly, including elapsed times. Each full-shape run used 20 D stubs, 33 M stubs and two synthetic CPU FISTA solves. Both solves completed 1,000 iterations, verified safetensors reload and skipped fitting on restart. These fixtures establish no real-data performance or convergence.

## Other findings

| ID | Status | Round 4 evidence |
|---|---|---|
| H1 | Resolved | Manifest changes, missing bindings, implementation drift and row-order drift failed before reservation. |
| H2 | Resolved | Ordered feature indices and lengths are checked before fit or recovery. Subset, held-out substitution, index digest and exclusion regressions passed. |
| M1 | Resolved | Both seals reject matching false official identities. Independent order and net digests agree. |
| M3 | Resolved | All 363 constants mapped to exact zero with uniform and registered weights at both sizes. Reload regression passed. |
| M4 | Resolved | CPU doubles passed single-passage repeat, shuffle and unrelated-row tests. Real-model behavior remains untested. |
| M5 | Resolved | Both seed reports and fold nets agree. Panel costs, top-three changes and intervals reconciled in the suite. |
| M6 | Resolved | Incomplete D, Boolean gradients in either seal, invalid norms and fractional steps failed the required checks. |
| M7 | Resolved | All four signed placeholders are present and null. Both verifiers reject each missing key. |
| L1 | Resolved | Receipt bytes were invariant and published solver telemetry agreed exactly. |
| L2 | Resolved | Local concurrency, restart and stale reservations passed. A single scoring authority or equivalent verified shared locking remains required. No cross-host test ran. |
| L3 | Resolved | Three D400 summaries retain their hashes. Eight recorded log sizes and digests agree between summaries. Underlying corpora were not reopened. |

## Patch and protected inputs

- `patch -p1 --dry-run` exited 0 against temporary originals without offsets or fuzz. SHA-256 was `365b68a4f24e0dc07a6b6c6e1d9dce07a66e0465805ed3566d3630b688907eb3`. The patch targets five source and six test files, with zero R1 shims or `parents[4]` references. Temporary application matched all 13 Python files after accounting for the isolated copy's two test-root references.
- All 64 inventoried inputs stayed byte-identical during review. All 44 protected inputs matched Round 3, including original R12, the R1 copy and reports, signed documents, D400 summaries and both R12 ZIPs.
- The registry's signed projection hashes to `e697cb316efb4c540383a90deaf2c8a536266619abcb82d71c8c87aa049dc6e2`. Its file SHA-256 is `8887aa4fe68a110f15cf6eb7c112a611532c4fe7009ae450929f41ccf734bbae`. All 18 gap counts matched the signed snapshot, with 5,157 filled and 2,043 missing cells. No data was admitted.
- The schema test read the permitted Dev50 projection. Scoring used only synthetic fixtures. No protected datasets, GPU, real training, production scoring, remote operations, paid services or executable deserialization were used.
