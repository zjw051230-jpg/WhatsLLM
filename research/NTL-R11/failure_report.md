# NTL-R11 Failure, Incident & Early-Stop Report

- **Experiment**: `NTL-R11` (`PARTIAL_EARLY_STOP_BY_USER`)
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`

---

## 1. Early-Stop & Uncompleted Runs

Per user instruction at `2026-12-13 05:54 CST`, remote GPU 5 training was cleanly terminated (`tmux kill-session -t r11_pipeline`, GPU 5 verified idle at `14 MiB / 0%`) and R11 was closed as a **`PARTIAL`** run:
- **Completed (`44` fits)**: `C296` (`5/5 × 2 seeds = 10`), `F` (`5/5 × 2 seeds = 10`), `FM` (`5/5 × 2 seeds = 10`), `L` (`seed=20261207`, `5/5`), `M` (`seed=20261207`, `5/5`), `X` (`seed=20261207`, `4/5` — Folds `0,1,2,3`).
- **Not Completed**: `X` Fold 4 (`seed=20261207`, interrupted in-flight and discarded), `L`/`M`/`X` `seed=20261208` (`15` fits), and optional branches `P`, `N`, `SC`.
- **No Extrapolation**: `X` is excluded from all `900`-row tables and reported solely in `partial_4fold_x_diagnostic.json` (`720` rows, Folds `0–3`). Pre-registered promotion thresholds (`420` / `423`) were NOT lowered.

---

## 2. Engineering & Safety Disclosures (All Resolved)

1. **Preflight Metadata Disclosure**: During implementation (`ntl-r11-luna-implement`), Luna inspected the first 5 header/index lines of `research/NTL-R06/artifacts/r06_split_assignments.csv` (which listed `holdout_legacy` assignment IDs) and ran `git status` (showing filenames). **Zero** Holdout prompt text, labels, or AnyRouter file contents were read; the file was not reopened.
2. **AppleDouble `._*.py` Remote Glob**: Initial macOS `tar` without `COPYFILE_DISABLE=1` emitted AppleDouble `._*.py` sidecars on remote, causing `test_r11_contracts.py`'s AST glob to fail UTF-8 decode. Resolved by skipping `._*` in `test_r11_contracts.py` and enforcing `COPYFILE_DISABLE=1` on all subsequent transfers (zero remote deletions).
3. **Orchestrator Free-GPU Slot Selection (`train_runner.py:492`)**: Fixed `eligible[len(active) % len(eligible)]` to select from `[g for g in eligible if g not in used_gpus]` and redirected worker stdout/stderr to `runs/NTL-R11/logs/`.
4. **Backbone `spm.model` & Pinned `pytorch_model.bin` (`contracts.py`, `model.py`)**: Remote official `microsoft/deberta-v3-large` cache uses `spm.model` (SentencePiece) and single-file `pytorch_model.bin` (`SHA-256 = dd5b5d93e2db101aaf281df0ea1216c07ad73620ff59c5b42dccac4bf2eef5b5`). Updated `contracts.py`/`model.py` to accept `spm.model` and hash-pinned `pytorch_model.bin` without relaxing SHA-256 verification.
5. **Pandas String `dtype=object` in `write_numeric_npz` (`train_runner.py`)**: Pandas `.astype(str).to_numpy()` returned `dtype=object`, rejected by the no-pickle guard. Cast all string metadata arrays to fixed-width NumPy Unicode `np.asarray(..., dtype=str)` and added non-destructive `frozen-cache-attempt-N` rollover (zero remote deletions).
6. **GPU 0/1/2 Idle `comfytv` Guard**: GPUs `0, 1, 2` carried `426 MiB` idle `comfytv-deploy` compute daemons, which our strict zero-process guard refused; R11 ran exclusively on completely empty **GPU 5** (`14 MiB / 0` foreign processes).
7. **Same-Model Audit Limitation**: Per R11 §0, independent raw-OOF recalculation was performed by a fresh read-only `GPT-6 Luna Max` thread (same model family as the implementer).
