# NTL-D400-S1 Resume

## Current execution status

`NO_REAL_TRAINING_OR_SCORING_EXECUTED` · `N=0 < 50` · `WAITING_A400` · `training_permission=READY_PENDING_AUTH` · `scoring_permission=READY_PENDING_AUTH` · `r12_production_status=NOT_AUTHORIZED`.

The registry is still `LOCKED_PRE_SCORE`. No GPU, remote operation, real model fit, real Dev50 scoring, protected-data access, or R12 production action occurred. The generated run matrix is a plan only. The synthetic receipt is not model or outcome evidence.

## Synthetic preflight verification

- Every epoch has **7,920 positions**: 40 fixed and 400 replacement positions for each of 18 classes. A fit has **23,760 positions**, **220 updates per epoch**, **660 updates per fit**, and an effective update of **36** positions (`4 × 9` microbatches).
- Exact mass is **2:1 fixed to replacement** per class: fixed mass `1/27`, replacement mass `1/54`, total `1/18`; position weights are `1/1080` and `1/21600` (single-position ratio `20:1`). No batch, source, or microbatch renormalization is applied.
- CPU FP32 gradient comparison applied synthetic attention masks and padded tokens, with uneven fixed counts `[0,1,3,0,2,0,1,0,0]` across the nine microbatches (7 fixed, 29 replacement): max absolute difference **`5.960464477539063e-08`**, max relative difference **`1.6198573780372935e-07`** (`atol=1e-6`, `rtol=1e-5`).
- Synthetic schedules verified D0/D50/D100/D200/D400 replacement repeats per epoch of **10/8/4/2/1** and exact class mass. The whole-component solver produced nested synthetic tiers; its infeasible nested D3 tier was recorded as `NO_NESTED_WHOLE_COMPONENT_SUBSET`.
- One 10,000 × 50 `PCG64(20261207)` draw matrix was generated once, reused for combined and per-seed paired metrics, and matched **`6c6e6736e16b5568c896665fbb4fcb8e690e6172462069c66ed44745339dfb15`**. Synthetic evaluation exercised FP64 two-seed logit averaging, stable softmax, Unicode raw-string ranking, paired prompt bootstrap, metrics, and all **8/8** continuation checks.
- The CPU-only suite passed **22 tests**. The receipt SHA-256 was **`be5aace154edadd163c0c9dd16ec554a980e2e409dc79af6b502e043dd34f174`** both before and after `unittest`.
- Machine-readable receipt: `research/NTL-D400/S1/S1_SYNTHETIC_PREFLIGHT.json`.

## L40 budget estimate

The R11 ledger reports **5 completed L fits totaling 2,223.17 seconds**, or **444.634 seconds per fit**, on an NVIDIA L40. The R11 DeBERTa-v3-large registry records **3,953 fit rows over 3 epochs** (11,859 row presentations per fit). Scaling linearly by total positions to S1's **23,760 positions per fit** gives a factor of **2.003541614**, or an estimate of **0.247456 GPU hours per S1 fit**.

| Planned scope | Fits | Estimated L40 GPU hours |
|---|---:|---:|
| D0 only | 10 | 2.474563 |
| Primary D0 + Dk | 20 | 4.949126 |
| All five tiers | 50 | 12.372816 |

These are linear telemetry-based estimates, not measured S1 runtimes or compute authorization. The 50-row matrix is at `research/NTL-D400/S1/RUN_MATRIX.csv`; every row remains `NOT_STARTED` and `PENDING_CONTROLLER`.

## Resume prerequisites and triggers

1. Keep the original `research/NTL-D400/S1/S1_REGISTRY.json` unchanged. A Controller-issued runtime copy must preserve its locked projection and fill the six pre-fit digest slots with valid lowercase SHA-256 values. Matching, explicit training authorization documentation must exist; a digest alone grants no permission. Its signed scope binds `admitted_N`, `arms`, `d0_only`, and `primary_tier` to the snapshot, manifest, and run-matrix digests.
2. **D0-only trigger:** Controller explicitly authorizes a D0-only run using an empty external snapshot, approved resource caps, the frozen Dev50 interface, and an execution lock. The training authorization must bind `admitted_N`, name only `D0`, set `d0_only=true`, and set `primary_tier=null`. Scoring remains a separate authorization after outputs are sealed.
3. **D0 + Dk trigger:** first freeze a cutoff snapshot with `N >= 50`, admission and exclusion evidence, whole-component nested tiers, and the run matrix/resource cap. Choose the largest feasible nonzero tier from `{50,100,200,400}` before any fit. Controller must issue explicit training authorization for `D0` plus that `Dk` with the same `admitted_N` and `primary_tier`; scoring requires the final two bindings and a separate authorization bound to the sealed predictions manifest and same arm scope.
4. The six pre-fit bindings are snapshot, admission manifest, nested tiers, run matrix, training authorization, and execution lock. Before scoring, all eight are required, including the sealed-predictions manifest and scoring authorization. Any missing or invalid digest, scope mismatch, integrity failure, or authorization absence keeps the affected action blocked.

## Resumable commands

Run these from the repository root. The first two are safe synthetic/plan operations. The last two are authorization-gated entry points and currently return a structured blocker because no runtime registry or authorization documents exist.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m whatsllm.experiments.d400.s1_cli --mode preflight-synthetic --out research/NTL-D400/S1/S1_SYNTHETIC_PREFLIGHT.json
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m whatsllm.experiments.d400.s1_cli --mode generate-run-matrix --out research/NTL-D400/S1/RUN_MATRIX.csv
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m whatsllm.experiments.d400.s1_cli --mode train --registry research/NTL-D400/S1/S1_RUNTIME_REGISTRY.json --authorization-dir research/NTL-D400/S1/authorizations
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src reproduction/.venvs/ntl-r01-n09-mps/bin/python -m whatsllm.experiments.d400.s1_cli --mode score --registry research/NTL-D400/S1/S1_RUNTIME_REGISTRY.json --authorization-dir research/NTL-D400/S1/authorizations
```

The train and score modes validate bindings and authorization, then refuse execution because this synthetic-only package does not bind a real-data execution backend. Keep them blocked until the separately authorized backend and evidence are available.
