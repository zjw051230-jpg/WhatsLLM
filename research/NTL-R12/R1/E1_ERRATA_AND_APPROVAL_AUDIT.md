# NTL-R12-R1 E1 勘误与历史执行凭据核验（`E1_ERRATA_AND_APPROVAL_AUDIT.md`）

- **Experiment**: `NTL-R12-R1` · `WAITING_A400`
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`
- **原文件保留原则**：原 `research/NTL-R12/WAITING_A400_STATUS_AND_RESUME.md`、原 `EXPERIMENT_REGISTRY.json`、原 `ASTRA_DECISION.md` 与原阶段包 `WhatsLLM_NTL_R12_WAITING_A400_Stage_Bundle.zip`（SHA-256 `b5c926d2a9dfdbf97ab1ad68a1a1544c481809eee18fe5a40169a8fed914dd44`）均**逐字节原样保留**，仅于本文件单列勘误与核验记录。

---

## 1. E1 探索试点勘误（§2.6）

- **勘误项**：原 `research/NTL-R12/WAITING_A400_STATUS_AND_RESUME.md` §2 表格中 `SmolLM2-1.7B` 的 `R` 命中数误植为 `172`（手写笔误）。
- **权威更正值**：依据原始落盘 `research/NTL-R12/DEV50_EXPLORATORY_E1_PILOT.json` 及 5 折算术复算（经 `GPT-6.3 Astra high` 于 `ASTRA_R1_SPLIT_DIFF_REVIEW.md` 独立复核）：
  - `SmolLM2-1.7B` `R`：**`179 / 900`**（`BA_18 = 0.198889`，`LL = 3.2288`）
  - `SmolLM2-1.7B` `P`：`148 / 900`（`BA_18 = 0.164444`，`LL = 3.4505`），`P − R = -31 hits`（`-3.44pp`，`95% CI [-5.78, -1.00]pp`）
- **治理边界**：
  - E1 维持 **`NO_GO`**，严禁升级或用于修改 R12 主协议 / 观察者 / FISTA 步数或容差；
  - E2（多阶残差/校准扩展）未获独立授权，**未启动**。

---

## 2. 既有 E1 与 Smoke 执行凭据核验（只读核对，禁止补签）

仅核对当时已实际存在于远端受控路径 `reproduction/runs/NTL-R12/evidence/` 的 JSON 文件（不补签、不伪造新凭据）：

| 既有文件（远端路径） | 范围（`scope`） | 核验状态 | 约束字段摘要 | SHA-256 |
|---|---|---|---|---|
| `reproduction/runs/NTL-R12/evidence/approval_smoke.json` | `smoke-fold0-train-only` | **已存在并核验** | `approval=APPROVED`, `new_cloud_spend_usd=0`, `network_access=false`, `local_model_cache_only=true`, `remote_deletions=false`, `protected_data_access=false` | `2326e0991b385d82c97af248c308e42252b1ccb2b804ceef6291c8926d0122b5` |
| `reproduction/runs/NTL-R12/evidence/approval_dev50_pilot.json` | `dev50-pilot-E1` | **已存在并核验** | `approval=APPROVED`, `new_cloud_spend_usd=0`, `network_access=false`, `local_model_cache_only=true`, `remote_deletions=false`, `protected_data_access=false` | `e2b3ba0e04c610c466befa8faa0a57ad9e035f3448a6535bda2bd2ab1cd8be5e` |
| `reproduction/runs/NTL-R12/evidence/smollm2_1_7b_manifest.json` | `HuggingFaceTB/SmolLM2-1.7B` | **已存在并核验** | 10 份本地文件摘要，含 `model.safetensors` | `ef940f2b2150ab42b9c82a511f723edc9503dcdfcc3f315a44e9036a1f9dd8ef` |
| `approval_run_main.json` / `approval_run_source_check.json` | `run-main` / `run-source-check` | **未核验 / 尚未签发（`WAITING_A400`）** | 待 A400 齐备且独立许可齐备后再行核验 | `UNVERIFIED_NOT_ISSUED` |
| `NTL-R12_Stage_Review_and_Fix.zip`（Goal §1 提及附件） | 工程候选补丁附件 | **`UNKNOWN`（本机及工作区均未找到）** | 已按 Goal §2 规范在隔离工程副本完整复现并独立实现全部修复与 41 项单测 | `UNKNOWN` |
