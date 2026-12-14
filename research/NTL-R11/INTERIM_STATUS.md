# NTL-R11 Interim Progress Snapshot

- **Snapshot UTC**: `2026-12-12T20:14:06Z`
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`
- **Training State**: **ACTIVE / UNINTERRUPTED** on authorized remote GPU 5 (`5, 19262 MiB, 46068 MiB, 100 %`)
- **Cloud Spend**: `$0.00` (zero GPU 0/1/2/3/4/6/7 touch, zero remote deletions, zero Holdout / `train.csv` / Lockbox access)

## Completed & Active Stages
- **Preflight & Telemetry**: COMPLETE (`p0 = 411 / 1.6304149365639864`, `C9 = 406 / 1.6987145069241827`, `R10-P02 = 399`, `R10-F02 = 403`; `deberta-v3-large` bundle SHA-256 `af1a24a1cb136e2e24f733c460c3b72abf2e8c47ef24abf54c8ef43f0fac8369`)
- **Astra 6.3 Design Sign-Off**: `GO` (`EXPERIMENT_REGISTRY.json` SHA-256 `eeeeffe7a09c583d3b9aabe8a4d04dfbaad5ab1d4ae9f8d3fac8b74b9933147b`)
- **Implementation & Unit Tests**: `7` source modules (`src/whatsllm/experiments/r11/*.py`) + `3` test suites (`tests/test_r11_*.py`), **`26 / 26` tests PASS** locally & remotely
- **Fold-0 GPU Smoke (GPU 5)**: `SMOKE_COMPLETE` (`2.36s`, peak VRAM `6,730.5 MiB`, `empty_pool_rows = 0`, `training_rows = 3,953`)
- **Frozen Controls (`C296`, `F`, `FM` × 5 folds × 2 seeds)**: **`30 / 30 COMPLETE`** (`4,133` rows extracted in `25.65s`, `feature_cache_sha256 = c27f62c4e596816733af7875b93f503874994029ae3112a1624dc6717dc75ba8`)
- **Core LoRA Orchestrator (`L`, `M`, `X` × 5 folds × 2 seeds = 30 fits)**: **IN PROGRESS** on GPU 5 (`active_logs`: `2`)

## Live Remote Manifest Counts
```json
{
  "C296:COMPLETE": 10,
  "F:COMPLETE": 10,
  "FM:COMPLETE": 10,
  "L:COMPLETE": 1,
  "ntl_r11_frozen_cache_v1:COMPLETE": 1
}
```

## Average Elapsed Seconds by Arm
```json
{
  "C296": 2.34,
  "F": 2.32,
  "FM": 6.28
}
```

> Note: This is an interim progress snapshot requested while GPU 5 continues training undisturbed. Final metrics, paired bootstrap CIs, switches, independent Luna read-only audit, and final `WhatsLLM_NTL_R11_Research_Bundle.zip` will be sealed upon training completion.
