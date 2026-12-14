# WhatsLLM · NTL-D400-S3｜总决报告与集中审批清单（`S3_DECISION.md`）

- **状态标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0` · **阶段封存并硬停止**
- **资源账**：新增费用 **`$0.00`** · 远端 L40 耗时 **`0.0 h`** · 真实训练 **`0`** 次 · 真实 Dev50 计分 **`0`** 次 · 新 API 生成请求 **`0`** 次 · 封存集（`train.csv` / 100-Holdout / Lockbox / 隐藏测试 / 未许可旧预测）访问 **`0`** 次
- **历史裁决与锚点保持不变**：保留 `p0 = 411/900 (LL 1.630415)` 与 `C9 = 406/900 (LL 1.698715)`；R11 维持 `PARTIAL`，R12 维持 `WAITING_A400 / NOT_AUTHORIZED`，E1 维持 `NO_GO`，E2 与 R13 不启动。

---

## 一、核心结论直答

| 必答项 | 本轮核实结果 |
|---|---|
| **A400 实际新增可用题数** | **`0 / 400`**（`N_tech = 0`、`N_admit = 0`、`N_comp = 0`；严格短答口径条件上限维持 `320 / 326` 题，保留短答为 `346 / 352` 题） |
| **历史回执保全与回连数** | **百炼 `qwen3.8-max`：`40 / 40` 批、`400 / 400` 行已抢先只读保全并通过严格双哈希精确核验**（`native_bailian_exact_batch`、`HTTP 200`、字面 `stop`、单条 `user` 消息、与输入和本地回答 400/400 精确一致，`receipt_evidence_sha256 = 1d025a4a...`，已由全新只读 `Sol high` 节点独立复算证实，且显式标明 `format_conversion_is_not_full_admission = true`）；**OpenRouter `gemini-3.7-flash`：`0 / 397`**（旧 key 只读查询返回 `HTTP 401`，本地无逐行 `generation_id`）；**Kimi `0 / 400`**（均来自首轮原生直连阶段）、**GLM `0 / 800`**（日志目录空） |
| **运行到哪一步（有无实测成绩）** | **无真实 Dev50 成绩**（现场未存在 Controller 签发的正式训练或计分许可，严守「执行者绝不代签」边界）。已完成本单全部三项核心工程改造并通过四轮独立审验清零（**`GPT-6.2 Sol` 终轮 `PASS / APPROVE`，`0 HIGH / 0 MEDIUM / 0 LOW`**，**`97 / 97` 项单测通过**，静态 AST 10 文件零禁用调用，12 文件可移植补丁 `d400_s3_backend.patch` 干跑通过），已就绪至「Controller 签发最小授权即可直接上卡」态 |
| **未测项与剩余风险** | ① 尚未在真实远端 NVIDIA L40 CUDA 上执行 24 层 `microsoft/deberta-v3-large`（2,048 维）900 篇冻结提取、GPU 显存释放校验与真实 Dev50 计分（所有单测均为合成张量/合成 R06 格式表/Mock CUDA）；② 内网只读实测已确认 8×L40 处于 `0%` 空闲（`GPU 5` 仅 `14 MiB` / 0 进程），但远端现有 `deberta-v3-large` 目录（`tree_sha256 = 2b5b98c5...`）仅含 `pytorch_model.bin`、**尚缺 `model.safetensors`**，签署 `EXECUTION_LOCK.json` 前须先零删除准备同级 `deberta-v3-large-safetensors/` 目录以满足 `use_safetensors=True` 硬边界；③ OpenRouter 若无逐行 `generation_id` 唯一映射，则 `gemini-3.7-flash` 397 格将无法通过汇总 CSV 完成单行准入；④ R06 Dev50 已被多轮复用，Route 2 即使全通过也仅支持另行申请独立验证，不可宣称独立泛化或替换 `p0` |
| **唯一下一步（推荐）** | **优先签批 Route 2（`G / B / U / L` 冻结 R06 Dev50 方法验证）两步分离授权中的第一步（训练与无标签封存，1 张当时空闲 L40、硬上限 `0.25` GPU-h）**，待封存清单产出后再批第二步（单次关联计分 + 全新只读节点独立复算）；外部数据 20 拟合对照（仅二选一：`D0 + P100` 或在 A 达 `≥200` 时优先 `D0 + D200`）继续暂缓，绝不依据 `G/B/U/L` 分数更改外部数据方案 |

---

## 二、三项优先问题的工程闭环证据（绝不以 `--help` 或合成成绩代表实跑）

1. **消除 `_paired_bootstrap` 零边界浮点误判**
   - 改为按整题（50 簇）累加 `int64` 净命中，对 10,000 次抽样（锁死种子 `20261207`，矩阵摘要 `6c6e6736e16b5568c896665fbb4fcb8e690e6172462069c66ed44745339dfb15`）整数和直接求线性 2.5%/97.5% 分位，仅在最后除以 `900.0`；同时修复 `_trigger_accounting` 跨厂商掩码缺陷并补齐 §4.3 候选/接受/拒改分层救回率、损失率、真类条件迁移、`L vs B/U` 迁移、被拒样本 `U−G` 反事实 LL 及零分母 `"unavailable"` 约定。
   - 精确零边界反例 `{15:2, 17:1, 24:2, 26:-1, 28:2, 30:1, 48:3, 49:-1}` 经本机及全新只读 `Sol high` 节点独立从零复算证实：**胜/平/负 = `9,748 / 115 / 137`**，整数 95% 下界与 `ΔBA` 95% 下界均为精确 **`0.0`**，**H1 与 H2 零边界测试均严格触发 `STOP`**。
2. **Route 2（`G / B / U / L`）真实运行入口、零外折泄漏封存与独立复算**
   - 预锁科学注册表 [ROUTE2_GBUL_REGISTRY.json](ROUTE2_GBUL_REGISTRY.json)（`route2_scientific_config_sha256 = a4945f12d53d1e81a2fe66f2eb97c1e75df0ae56a93d3d0b3c3add301ee2ab30`，显式共锁抽样种子 `20261207`）；加载时对全文科学体重新哈希核验，拒绝任何字段篡改。
   - **生产真实数据与安全边界**：支持冻结 R06 `900` 行 Parquet（`id, prompt_id, text, model, r06_dev_fold`）+ `2,699` 行 Split CSV（严格过滤 `partition == "dev_50"` 且 `r03_partition == "dev"`，按不透明 `id` 精确关联并映射到锁定 18 类），生产路径禁用外部模型/数据/探针/时钟注入；CUDA 预检前置到首次读数据之前，在进程可见命名空间内强制核验物理 GPU UUID（缺失 UUID 直接拒绝）与活跃计算进程；`from_pretrained(..., local_files_only=True, use_safetensors=True)` 锁定 2,048 维；`finally` 释放 GPU 并核验显存清零；将绝对路径 `canonical_budget_ledger_dir` 绑定进执行锁与训练授权，跨调用累计计量 `0.25` GPU-h 上限，超限安全 `STOPPED_BUDGET_CAP` 并如实上报已耗时长（零删除）。
   - **零外折标签泄漏**：`ExclusionScopedLabelProvider` 按排除集合严格供签（50 排除头 + 60 内校准 + 15 终校准 + 15 阈值 = 140 项零交集审计）；合成 5 折全量外折标签置换测试证实外折所有预测、候选、拒改与阈值**位级不变（`max_abs_diff = 0.0`）**；训练阶段仅封存无标签 `predictions.safetensors` 与清单（`outer_fold_scores_computed = false`），不计算外折成绩。
   - **两阶段信任锚点 + 独立单次关联计分 + 纯 NumPy 独立复算**：训练阶段信任锚点允许 `scoring_authorization_sha256 = null`；计分阶段须另批授权与更新后锚点，强制要求绝对路径 `canonical_ledger_dir`、不透明 `id` R06 关联（拒绝旧合成表回退与同题置换）、单一内存快照单次关联（`calls["n"] == 1`）、不可覆盖原子发布；`replay_scored_gbul` 绑定账本权威摘要并通过独立纯 NumPy 实现复算全部指标/抽样/H1–H3（故障注入篡改命中或门控必触发失配失败）。
3. **阿里云百炼原生 `response.body` 兼容性与六方历史凭证审计**
   - `s1_receipt_audit.py` 支持原生百炼多批次 `(batch_id, custom_id)` 联合校验（强制输入 JSONL、双 SHA-256、单条 `user` 消息、模型一致、整数 `200`、字面 `stop`、拒收冲突 `batch_id` 与混合格式，单文件入口禁止静默跳过提示词/批次校验）。详见 [A400_HISTORICAL_RECEIPT_S3_AUDIT.md](A400_HISTORICAL_RECEIPT_S3_AUDIT.md)。

---

## 三、集中审批清单（超出本单权限事项）

| 顺位 | 申请事项 | 预估成本 / 规模 | 最小审批材料 |
|---|---|---|---|
| **唯一优先 · 授权 1** | 签批 Route 2（`G/B/U/L`）训练与无标签预测封存（`route2_gbul_train`） | **1 张空闲 L40 · 硬上限 `0.25` GPU-h**（仅冻结 R06 Dev50，零外部数据） | [ROUTE2_APPROVAL_BUNDLE.md](ROUTE2_APPROVAL_BUNDLE.md) + [ROUTE2_GBUL_REGISTRY.json](ROUTE2_GBUL_REGISTRY.json) |
| **唯一优先 · 授权 2** | 待授权 1 封存后，另行签批 Route 2 单次关联计分（`route2_gbul_score`）与全新只读节点独立复算 | **`0` GPU-h**（CPU 单次关联 + 独立复算） | 绑定授权 1 实际产出的 `sealed_predictions_manifest_sha256` 与绝对路径 `canonical_ledger_dir` |
| **可选只读排查（\$0.00）** | 若需最终确认 A400 `gemini-3.7-flash` 397 格路由，用户在 OpenRouter 导出 `2026-12-11..12` 对应项目 Activity CSV（不发密钥、不改日志开关、不发新请求） | **\$0.00 / `0` GPU-h** | 若导出后仍无逐行唯一绑定，维持 `0/397` 并停止追查 |
| **暂缓（本单不启，二选一）** | 外部数据 20 拟合对照：**若 A400 仍 `<200` 且 `P137` 本地研究许可获批，仅提 `D0 + P100`**；若 A400 先达 `≥200` 且满足整簇/预算/锁定，改为优先提 `D0 + D200` | **`≈ 4.95` L40 GPU-h**（`P50` 关闭，本单绝不启动） | [P137_INDEPENDENT_PREP.md](P137_INDEPENDENT_PREP.md) + [P137_PUBLIC_CONTRAST_REGISTRY.json](../S2/P137_PUBLIC_CONTRAST_REGISTRY.json) |

---

## 四、可复现验证命令与审验台账

```sh
# 1. 复现全量 97/97 项单测（含 S1/S2/S3 零边界、百炼原生校验、Route 2 R06 生产路径与故障注入）
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=runs/NTL-D400/S3_backend_copy/src:src \
  reproduction/.venvs/ntl-r01-n09-mps/bin/python -m unittest -v \
  runs/NTL-D400/S3_backend_copy/tests/test_d400_s1.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s2_real_backend.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s2_gbul.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s3_bootstrap_and_bailian.py \
  runs/NTL-D400/S3_backend_copy/tests/test_s3_route2_gbul.py

# 2. 合入正式树前干跑检验 S3 可移植补丁（12 个对称 a/b 文件）
patch -p1 --dry-run -i research/NTL-D400/S3/d400_s3_backend.patch
```

| 协作节点 | 实际任务标识 | 结果摘要 |
|---|---|---|
| **Gemini（总控）** | 本会话统筹、40 批百炼只读保全与实测、六方历史日志摸底、文档与封包 | 40 批 / 400 条百炼原始输出零费用落盘并实测 `400/400 PASS`；`P137` 准备与两步审批包落盘 |
| **GPT-6 Luna Max / High** | `ntl-d400-s3-luna-bootstrap-and-bailian` → `ntl-d400-s3-luna-route2-prod-entry` → `ntl-d400-s3-luna-fix-bailian` → `ntl-d400-s3-luna-round2-fixes` → `ntl-d400-s3-luna-microfix-f1-f2` | 完整实现并多轮加固全部三项核心问题，全量 **`97 / 97` 测试通过**，AST 零违禁调用 |
| **GPT-6.3 Astra (high)** | `ntl-d400-s3-astra-contract-audit`（只读） | 看分前合同深度审验，检出 F1–F11 并确认零边界 `9,748/115/137` 与 140 项标签隔离对齐 |
| **GPT-6.2 Sol (high / medium)** | `ntl-d400-s3-sol-review-and-replay` → `ntl-d400-s3-sol-rereview` → `ntl-d400-s3-sol-round3-signoff` → `ntl-d400-s3-sol-r4-approve-v2`（全新只读临时上下文） | 独立复算证实 40 批百炼 `400/400` 与 `20261207` 零边界 `0.0`；终轮签收 **`PASS / APPROVE`（0 HIGH / 0 MEDIUM / 0 LOW）** |
