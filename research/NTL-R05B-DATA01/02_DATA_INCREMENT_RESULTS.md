# NTL-R05B-DATA01 — 公开数据增量对照实验状态与接口验证（`02_DATA_INCREMENT_RESULTS.md`）

> **日期**：2026-12-08（北京时间）  
> **轨道 A3 执行状态**：**`NOT_EXECUTED_GATED_BY_ADMISSION_PENDING`**（严格遵守 A2 门禁：真实外部数据拟合行数 = **`0`**，未产生任何真实 D1 权重或 OOF，**绝不以空训练或模拟分数替代真实实验结果**）

---

## 1. 阻塞原因与严格零窥视/零偷跑证据

- **阻断门禁**：如 [`01_CLEAN_SOURCE_ADMISSION.md`](file:///Users/zhangjiawei/Documents/项目文档/WhatsLLM/research/NTL-R05B-DATA01/01_CLEAN_SOURCE_ADMISSION.md) 所述，`passages_clean:new` 清洗后留存 **`137` 个严格完整 18 类组（`2,466` 行，每类 137 行）**，具备良好的结构规模，但因 A2 规则原文（Kaggle Rules §2.6 / Discussion #752084）、原发布者缺失元数据（`LICENSE` / `provenance.jsonl`）及 6 家上游提供方 ToS 尚未完成一手核验，`admission_manifest.json` 锁定为 **`ADMISSION_PENDING`**（`no_training_authorized = true`）。
- **严格未运行操作确认**：
  - 真实 `passages_clean_new_candidate.parquet` 入训行数：**`0`**；
  - 真实 D0/D1 `B03` 及 `ModernBERT-base` 训练：**未运行**；
  - 远端 8×L40 GPU 服务器：**零连接、零任务、零文件写入**；
  - R03 冻结 5 折 Dev 外折验证集：**未被用于任何筛选或特征拟合**；
  - R04 冻结 `B03` 历史对照（Pooled BA `0.3232`，Macro-F1 `0.3160`，LogLoss `2.2670`）保持原样未改动。

---

## 2. 已就绪的 A3 训练与门禁接口（一经 A2 批复即可零改造执行）

由 `GPT-6 Luna Max` 完成并经 `GPT-6.2 Sol` 独立逐行审查加固的 [`src/whatsllm/experiments/r05b_data01/track_a_train.py`](file:///Users/zhangjiawei/Documents/项目文档/WhatsLLM/src/whatsllm/experiments/r05b_data01/track_a_train.py) 已具备以下完整能力（全部通过合成内存夹具测试验证，**不触碰真实外部数据**）：

1. **全入口 Fail-Closed 准入门禁（`require_admitted_candidate` + `_VerifiedCandidateBundle`）**：
   - 解析 `admission_manifest.json` 时启用严格 `object_pairs_hook`，拒绝任何精确重复或大小写/空白折叠冲突的 JSON key；
   - 严格校验 `admission_status == "ADMISSION_PENDING"` 拒训、要求显式 `no_training_authorized is False`、要求 `admission_gate_checklist` 全部字段符合严格白名单（任何 `False`、非空/非规范拼写的 `unverified` 变体、顶层与嵌套审批矛盾均抛出 `PermissionError`）；
   - 对候选 Parquet 文件执行**单次 `read_bytes()` 快照读取**，直接对同一内存字节流计算 SHA-256 并通过 `io.BytesIO` 解码（消除哈希与解码间的 TOCTOU 替换风险），同时复核路由白名单、严格 18 类平衡和 `rejection_reason == "NONE"`；
   - `fit_paired_cv` 与所有 D1 拟合入口均强制要求通过 `require_admitted_candidate` 签发的内部校验令牌，直接传入裸 DataFrame 或篡改令牌会在特征拟合与 `estimator.fit` 前立即被 `PermissionError` 拦截。
2. **D0 vs D1 严格同构 5 折对照协议（B03 Sparse `B03_combined_sparse_xrtok_lr`）**：
   - 沿用冻结 R03 五折官方 Dev（`2,159` 行，`[432, 432, 432, 432, 431]`，canonical split SHA-256 `03b280a6...`）；
   - **D0**：仅用官方 80% 外折训练样本（每条权重 `1.0`），在官方 20% 外折验证；
   - **D1**：相同官方 80% 外折训练样本（相对权重 `1.0`）+ 严格 18 类完整外部候选组（相对权重 `0.5`，仅加进外折训练集，**绝不混入验证集**）；
   - **显式权重与类平衡交互**：`compute_effective_weights` 按类内归一化计算每条样本的有效权重，确保每个类别总有效质量严格相等，且同类别内官方样本与外部样本的有效单行权重比精确保持 **`2 : 1`（`1.0 : 0.5`）**；
   - **严格折内拟合与一致评估**：词表、跨分词器特征缩放与逻辑回归全部严格在各外折训练集内完成；配对 2,000 次整题（`prompt_id`）cluster bootstrap 采用与 `src/whatsllm/metrics.py` 完全一致的 `float64 eps` log-loss 截断规则。
3. **CLI 实测结果（`--check-only`）**：
   - 运行 `python -m whatsllm.experiments.r05b_data01.track_a_train --check-only` 实测返回：
     `{"status": "ADMISSION_PENDING", "d0_executed": false, "d1_executed": false, "external_rows_fit": 0, "model_fit_started": false}`。
4. **合成夹具全链路回归测试（`tests/test_r05b_data01_track_a.py`，18 / 18 PASS）**：
   - 在完全隔离的合成内存夹具上验证了：5 折折内拟合、类内 `2:1` 有效行权比、18 类等权质量、bootstrap log-loss 精度一致、以及全部 10+ 项失败注入拦截（`ADMISSION_PENDING`、裸 DataFrame 绕过、篡改哈希、非白名单路由、不平衡类、矛盾审批、`verified=false`、`Unverified` 变体、重复 JSON key、TOCTOU 文件替换）。

---

## 3. 下一阶段（待 A2 解除门禁后）预设规模与执行路径

若 Controller 在审阅 [`01_CLEAN_SOURCE_ADMISSION.md`](file:///Users/zhangjiawei/Documents/项目文档/WhatsLLM/research/NTL-R05B-DATA01/01_CLEAN_SOURCE_ADMISSION.md) 后补齐缺失证据并正式批复准入：
1. **首轮预注册规模**：直接使用全部 **`137` 个严格完整 18 类组（`2,466` 行，每类 137 行）**，不引入 `incomplete_pool`（`767` 行）或 `quarantine`（`925` 行）；
2. **优先低成本 CPU 对照**：先跑 `B03` 5 折 `D0` vs `D1`（预计耗时 `< 5` 分钟），输出完整 BA、Macro-F1、LogLoss、18 类 Recall、逐折 BA 及 2,000 次整题 bootstrap 95% CI；
3. **可选第二骨干对照**：若 `B03` 显示有效信号且用户授权明确覆盖远端 L40 训练，再在空闲 L40 卡位跑纯 `CE`（不混入 SupCon/Hard-Sibling）的 `ModernBERT-base` `D0` vs `D1` 同硬件同种子同 epoch 对照。
