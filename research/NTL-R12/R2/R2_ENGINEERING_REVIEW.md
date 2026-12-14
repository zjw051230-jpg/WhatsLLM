# NTL-R12-R2 Engineering Review

## Scope and status

The Astra engineering findings H1, H2, M1–M7, L1–L3 are addressed in the isolated copy at `runs/NTL-R12/R2_engineering_copy/`. The original R12 source/tests and R1 copy/reports remain read-only. The R2 attachment ZIP was not present on disk (`UNKNOWN`) and was not applied. All verification described here is synthetic and tagged `LOCAL_RESEARCH_ONLY` / `NOT_SUBMISSION_CLEARED`.

The prior 65-file protected inventory still matches for original R12 source/tests, R1 copy/reports, registry, D400 R2 files, and existing ZIPs. That inventory predates Astra's Round 2 update; the updated `ASTRA_R2_INDEPENDENT_*` files were read-only inputs in this pass and were not written. `ASTRA_DECISION.md` was not edited. The portable patch includes only original `src/whatsllm/experiments/r12/*.py` and `tests/test_r12_*.py` paths, retains symmetric `a/` and `b/` headers, and excludes R1 isolation shims and the nested-copy path adjustment.

## Finding-by-finding fixes

| Finding | Fix and regression evidence |
| --- | --- |
| H1 | Both sealed bundles and the execution lock pin the original admission-manifest byte SHA-256. Runtime bindings remain four distinct slots; the registry file SHA is not substituted for the fourth binding. Scoring recomputes actual implementation and row-order digests and compares them to the lock before reservation. Changed manifest bytes, missing runtime key, and implementation/row-order drift each fail with `calls["n"] == 0`. |
| H2 | M dispatch requires one-dimensional integer `train_indices`/`val_indices` with exact dtype, length, value, and order equality to the corresponding membership-frame `row_index`; labels and weights must each match the selected training length. These checks run before fitting and before checkpoint recovery. M state/checkpoint/sealed records store ordered `train_indices_sha256` and `val_indices_sha256`; `score-sealed` recomputes both from controlled ordered row arrays before reservation. Exclusion proofs now compare `excluded_prompt_ids_sha256` against the controlled held-out prompt set exactly. Regression tests reproduce the 36-row selection against 7,920/6,480-row frames, held-out 18-row substitution, all four bundle/index-digest tampering combinations, and an altered excluded-prompt digest; every pre-join case asserts zero callback calls. |
| M1 | Seals require raw official prompt-ID digests from controlled official metadata; decimal rank strings cannot stand in as identities. The scorer checks official identity digests against controlled metadata before joining labels and reconciles every ranked net-hit vector with grouped hits and its exact total. Identically substituted fake identity arrays in both bundles fail before the join. |
| M2 | Export paths inside or overlapping the persistent ledger are rejected before ledger access. `Path(os.path.realpath(...))` resolves symlink components before parent traversal; raw export paths containing a `..` component are rejected before reservation. Both `evaluate_sealed_r12` and CLI `score-sealed` check overlap against the same canonical destination passed to the writer. The alias guard resolves the deepest existing ancestor for both paths, compares existing endpoints to opposite path ancestors with `samefile`, checks resolved ancestry, and case-folds paths when the filesystem is case-insensitive. Native case-alias tests cover present and absent ledgers. Two-lock regressions cover both a ledger-child link and a sibling export link with the caller's ledger present and absent: all four cases assert zero reservations, zero joins, unchanged lock B authoritative bytes, and a successful cached lock B read with zero extra joins. A CLI test verifies traversal rejection before evidence or ledger access. A single per-lock `flock` protects reservation creation, authoritative reads, join, and publication. The report is staged in the ledger directory, flushed with `fsync`, and published using `os.replace`; the shared JSON writer uses the same atomic publication pattern. Concurrent starts, changed/deleted exports, and retries reuse the one authoritative report; the callback is observed once. A reservation without its report remains and blocks retry. |
| M3 | Weighted standardization detects exact constant columns from raw active training values before centering. Constants map to exact zero even when validation contains 2.0. Regression coverage uses FP64 all-ones 7,920×363 and 6,480×363 matrices and repeats the check after safetensors save/reload. |
| M4 | D inference accepts only exact integer `batch_size=1` and tokenizes one passage per call. CPU-only regression coverage checks repeat, shuffle, and unrelated-row invariance and rejects batch sizes other than one. |
| M5 | Signed reports now include fold nets inside each seed report, overall top-3 coverage change, panel outside costs, beyond-top-3 rescues/losses, and per-panel prompt intervals. Tests independently sum seed folds and panel prompt vectors and reconcile the panel row/outside-cost totals. |
| M6 | Every D record must carry both `completed=True` and `status="completed"`. Every M record requires a JSON integer/float `grad_norm` (Boolean, string, null, and other types rejected), finite `0 <= grad_norm <= 1e-4`, convergence, and `type(iterations) is int` with exactly 1,000 iterations. Incomplete D, negative finite gradient, Boolean `false` in either main or source records, and float `1000.5` iterations fail before label access. |
| M7 | Before registry projection and before runtime filling, all four signed runtime placeholder keys must be explicitly present and exactly null: manifest, snapshot, source-folds, and execution-lock SHA-256. Missing each key in turn fails in both `verify_scientific_registry` and `verify_a400_runtime_bindings`. |
| L1 | Normal full-shape unittest runs keep receipt data in memory and use temporary directories for artifacts; they do not overwrite `R2_SYNTHETIC_TESTS.json`. The dedicated `generate_r2_receipt.py` command runs the suite and atomically creates the single combined receipt. The JSON SHA-256 before and after the standalone suite was identical. |
| L2 | Production requires a single scoring authority process or verified shared storage with equivalent atomic/exclusive lock semantics. The local `flock` ledger is not a claim of cross-host locking guarantees. |
| L3 | Round 2 independently rechecked all 8 log byte counts and SHA-256 values, aggregate receipts, and cross-block summaries without reopening response corpora or reconstructing row-level proofs. |

## Test counts and commands

The Round 2 Astra-reviewed suite contained 63 raw test methods; this final R2 suite contains 73, all passing. Receipt generation passed all 73 tests in 25.881 seconds. The standalone full-suite run after receipt generation passed all 73 tests in 26.787 seconds and left the receipt SHA-256 unchanged.

Full suite from the project root:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-R12/R2_engineering_copy/src:src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m unittest -v runs/NTL-R12/R2_engineering_copy/tests/test_r12_*.py
```

Generate the combined receipt, including the full suite and full-shape synthetic run:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-R12/R2_engineering_copy/src:src reproduction/.venvs/ntl-r01-n09-mps/bin/python runs/NTL-R12/R2_engineering_copy/tests/generate_r2_receipt.py
```

Regenerate the portable `diff -ruN` patch. This stages only the selected R12 Python sources and tests and removes the nested-copy root adjustment from the patch:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-R12/R2_engineering_copy/src:src reproduction/.venvs/ntl-r01-n09-mps/bin/python runs/NTL-R12/R2_engineering_copy/tests/generate_r2_portable_patch.py
```

Validate the generated patch against a temporary tree containing only the original R12 Python sources and tests:

```sh
patch -p1 --dry-run -i research/NTL-R12/R2/r12_r2_minimal_portable.patch
```

Boundary and full-shape regressions independently:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-R12/R2_engineering_copy/src:src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m unittest -v runs/NTL-R12/R2_engineering_copy/tests/test_r12_r2.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-R12/R2_engineering_copy/src:src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m unittest -v runs/NTL-R12/R2_engineering_copy/tests/test_r12_r2_full_shape.py
```

## Exact bootstrap boundary regression

This is a **synthetic regression only**, never evidence of empirical gain. The 50 integer ranks contain 15 rescues, 6 losses, 29 unchanged prompts, net `+9` hits, and fold deltas `[0, 0, 1, 4, 4]`. It uses `PCG64(20261207)`, 2,000 draws, and the linear quantile.

| Prompt order | Wins / ties / losses | 95% BA CI | 95% CI in percentage points | Decision |
| --- | ---: | --- | --- | --- |
| Legacy unpadded string re-sort (`0, 1, 10, 11, ...`) | 1952 / 17 / 31 | `[0.0011111111111111111, 0.02]` | `[0.1111111111111111, 2.0]` | `DEV_GAIN` (false promotion) |
| Fixed integer-rank order `0..49` | 1927 / 28 / 45 | `[0.0, 0.018916666666666516]` | `[0.0, 1.8916666666666515]` | `INCONCLUSIVE` |

The fixed lower bound is exactly zero and therefore is not strictly positive. The receipt includes both complete aligned vectors, their vector hashes, both ordered-prompt digests, and the shared draw digest `e55537e131209dcbb9afaa5983f1a8613c5b63abe3ce0e3320b493e0e87c28ec`.

## Full-shape synthetic entrypoints and FISTA telemetry

The actual `run-main`, `run-source-check`, and `score-sealed` entrypoints ran with synthetic inputs at the production shapes. Both D and M dispatches passed the exact official:external training mass of 1:2 (one-third and two-thirds by weight).

| Entrypoint | Rows/fold | Official + external | D dispatches | M dispatches |
| --- | ---: | ---: | ---: | ---: |
| `run-main` | 7,920 | 720 + 7,200 | 10 stubbed | 25 total: 1 real FISTA, 24 stubs |
| `run-source-check` | 6,480 | 720 + 5,760 | 10 stubbed | 10 total: 1 real FISTA, 9 stubs |

**D dispatches stubbed: 20 total.** Across 35 M dispatches, 33 were synthetic shape stubs and two ran the real CPU FP64 FISTA solver on full-shape synthetic matrices. Exact telemetry below matches `R2_SYNTHETIC_TESTS.json`:

| Phase | Matrix | `Lmax` | Final full gradient norm | Converged | Steps | Wall seconds | Checkpoint/restart |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| Main | 7,920×363 | 0.5394117647058211 | 1.5375629505359364e-16 | true | 1,000 | 2.878998208005214 | safetensors written/reloaded; restart skip verified |
| Source-check | 6,480×363 | 0.5394117647058166 | 1.5488120463700523e-16 | true | 1,000 | 2.5842753340111813 | safetensors written/reloaded; restart skip verified |

Synthetic data cannot establish real-data convergence. The synthetic scorer observed one actual label-join callback. Positive E2E tests assert the real `calls["n"] == 1`; repeated export/restart and simultaneous-concurrency scenarios retain one callback total. The reservation-without-report and all targeted pre-join failures assert zero callback calls.

The full-shape receipt contains paired 95% intervals for main, source-official, and source-external outputs, including BA, LL, Macro-F1 recomputed from each resampled confusion matrix, and per-class recalls. The paired BA intervals are main `[0.09444444444444444, 0.3022222222222222]`, source-official `[0.09444444444444444, 0.3022222222222222]`, and source-external `[0.15347222222222223, 0.22666666666666666]`. It also contains the two-seed combined report and per-seed reports with fold nets.

## Protocol and isolation limits

The receipt checks both seeds (`20261207`, `20261208`), FP64 FISTA at fixed 1,000 iterations with `grad_norm <= 1e-4`, the `0.75 D / 0.25 M` probability blend, all six promotion gates, and source-reversal blocking when either official or external `ci_high < 0`. D inference validation receives only one passage at a time, and prediction-frame inputs are restricted to `(prompt_id, text, source, fold, row_index)`; model input is text only.

- No real data, production model dispatch, production scoring, real-label performance, or empirical gain was tested. All 20 D dispatches were stubbed; 33 of 35 M dispatches were shape stubs.
- No `train.csv`, Holdout, Lockbox, hidden test data, remote system, or GPU was accessed. No pickle/joblib serialization was used.
- The R2 attachment ZIP was absent and not applied. Submission clearance remains `NOT_SUBMISSION_CLEARED`.
- For production across hosts, use a single scoring authority process or verified shared storage with equivalent atomic/exclusive lock semantics.
