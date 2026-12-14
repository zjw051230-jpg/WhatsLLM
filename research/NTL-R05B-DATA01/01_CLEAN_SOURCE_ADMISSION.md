# NTL-R05B-DATA01 — 精选公开数据源清洗与准入门禁审计（`01_CLEAN_SOURCE_ADMISSION.md`）

> **日期**：2026-12-08（北京时间）  
> **轨道 A 状态**：**`ADMISSION_PENDING`**（清洗候选池、不完整池、隔离池与全部审计清单及 fail-closed D0/D1 训练接口已完成且通过独立验证；因实质合规/溯源证据未决，**未执行真实外部数据 D1 拟合**，R03 `admit = 0` 保持不可变）

---

## 1. 选定公开数据源与唯一版本绑定（A0）

- **唯一允许争取准入的 R03 源单元 ID**：`passages_clean:new`（仅限 `split == "new"`）
- **本机只读精确路径**：`downloads/name-that-llm-recommended-resources/github/rohanexploit-kaggle-name-that-llm-top20/data/ref_dataset/passages_clean.csv`
- **原文件 SHA-256（与 R03 冻结记录一致）**：`502653b8cc053bc1ef08920d0ddda892e8b656f14229e38e0755d8a2f079eaf9`
- **所在本机 Git 仓库提交（版本锚定）**：`rohanexploit-kaggle-name-that-llm-top20` HEAD `b8f764e2dddbb28a5758862d9651c76cb84b7bf1`
- **溯源核实**：伴随文件 `starter_notebook.ipynb` 表明该目录系 `prvsiyan's Extended Name That LLM Dataset` 的副本；但原始发布页引用的 `provenance.jsonl`、`provenance_summary.json`、`LICENSE` 及完整数据卡**在本机目录中全部缺失（`MISSING_LOCAL`）**，均已如实标记，无任何推测填充。
- **明确排除的替代来源**：`split=proxy_v1`（516 行）、`train_regen`（252 行）、`new2`（144 行）、`Dahal Pool/prvsiyan`（与本源重合 3,759 行且 telemetry 更弱）、`ntl_18model_corpus`（本轮仅在轨道 B 整理原始 Prompt，回答零入训）。

---

## 2. 确定性清洗治理、独立规则交集与严格划分守恒（A1）

由 `GPT-6 Luna Max` 编写确定性治理程序 [`src/whatsllm/experiments/r05b_data01/track_a_curate.py`](file:///Users/zhangjiawei/Documents/项目文档/WhatsLLM/src/whatsllm/experiments/r05b_data01/track_a_curate.py)（只读复用 R03 冻结 `.anti-codex-state/r03_local_artifacts/quarantine_index.json` 与哈希规范化规则，不读取 Lockbox 明文/标签、不修改 R03 `admit=0`、不删除原始文件、不使用任何外折模型预测结果筛样本）。

### 2.1 独立规则命中与精确交集（杜绝朴素相减）

在 `split=new` 全部 **`4,158` 行（`231` 个 18 模型 prompt 组）**上独立评估各规则：

| 规则代码 | 独立命中行数 | 说明 |
|---|---:|---|
| `R1_UNMAPPED_OR_NONCANONICAL_LABEL` | `0` | 全部 26 个观测 `requested_model_id / served_model_id` 精确映射至 18 个规范标签，且 `4,158 / 4,158` 行 `requested_model_id == served_model_id` |
| `R2_KAGGLE_PROXY_OR_UNKNOWN_ROUTE` | **`562`** | 全部为 `provider_route == "kaggle_proxy"`（覆盖 81 个 prompt 组中的 GPT/Gemini 单元；其余 150 个组零 `kaggle_proxy`） |
| `R3_R03_QUARANTINE_OR_OFFICIAL_OVERLAP` | **`450`** | R03 冻结官方单向重合/关联隔离（25 个 prompt 组：53 行直接官方近重命中 + 397 行关联传播；0 行 Benchmark 污染；0 行重构 prompt 重合） |
| `R4_QUALITY_OR_CORRUPTION` | `0` | 无空文本、拒答、截断、funnel 失败、异常 `finish_reason` 或源内重复文本 |
| **关键多路精确交集 `R2 ∩ R3`** | **`87`** | 同时命中 `kaggle_proxy` 与 R03 官方隔离的行数（故去重并集为 `562 + 450 − 87 = 925` 行，而非朴素相加 `1,012`） |

### 2.2 顺序瀑布与组级最终划分（严格互斥守恒）

| 阶段 | 输入行数 | 剔除/分流行数 | 剩余行数 | 说明 |
|---|---:|---:|---:|---|
| 原始 `passages_clean:new` | `4,158` | `0` | `4,158` | `231` 个 18 模型完整组 |
| 步骤 1：`R1` 规范标签与模型 ID 校验 | `4,158` | `0` | `4,158` | 全部通过精确别名表 |
| 步骤 2：`R2` 剔除 `kaggle_proxy` / 未知路由 | `4,158` | `562` | `3,596` | 移入 `quarantine` |
| 步骤 3：`R3` + 组级传播（任一行命中 R3 则整组隔离） | `3,596` | `363` | `3,233` | `450 − 87 = 363` 行净新增移入 `quarantine`（`25` 组整组隔离） |
| 步骤 4：`R4` 损坏/截断/重复校验 | `3,233` | `0` | `3,233` | 全部洁净 |
| 步骤 5：`R5` 组完整性分流 | `3,233` | `767` | **`2,466`** | `69` 个因 `kaggle_proxy` 残缺的组内 `767` 行洁净残余移入非训练 `incomplete_pool`（零复制/零填充/零重标）；剩余 **`137` 个严格完整 18 类组 = `2,466` 行**进入候选主池 |

- **严格守恒与互斥验证**：`2,466 (candidate) + 767 (incomplete_pool) + 925 (quarantine) = 4,158`，三集合原始行 ID 交集均为 `0`；组级别 `137 (STRICT_COMPLETE_CANDIDATE) + 69 (INCOMPLETE_CLEAN_GROUP) + 25 (QUARANTINE_R3_GROUP_TAINT) = 231`。
- **严格候选池特征与平衡性（`137` 组 / `2,466` 行）**：每类严格 **`137` 行**（零 prompt/label 共线）；路由分布为纯官方直连/OpenRouter（`anthropic` / `openai` / `google` / `openrouter`，`0` 行 `kaggle_proxy`）；词长中位数 `100.0`（均值 `114.2`，`p10=50`，`p90=206`，范围 `40–250`）；Markdown 率 `2.31%`，换行率 `0.0%`。
- **跨源规范化 Prompt 哈希重合检验**：对 `ntl_18model_corpus/prompts.csv`（3,638 行）、`rohan/data/extra_passages/prompts.csv`（1,000 行）、`rohan/data/extra_gpt_gemini/prompts_used.csv`（430 行）与 `rohan/data/reconstructed_prompts/train_prompts_reconstructed.csv`（150 行，SHA-256 `41357f85...`）执行规范化哈希比对，**重合数均为 `0`**（`dahal/pool_v1.parquet` 无 prompt 列已如实记录为不可比对）。
- **确定性复跑校验**：同一进程内完整构建两次，全部 7 个输出文件 SHA-256 **逐字节完全一致**。

### 2.3 受保护本机清洗产物清单（`data/curated/NTL-R05B-DATA01/`）

| 文件 | 角色 | SHA-256 |
|---|---|---|
| `passages_clean_new_candidate.parquet` | 受保护本地候选池（`2,466` 行 / `137` 组，**未准入**，不进报告 ZIP） | `e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b` |
| `passages_clean_new_incomplete_pool.parquet` | 不完整组洁净残余池（`767` 行 / `69` 组，不入训，不进报告 ZIP） | `6318d497b96987c4efa6daffb7e5848205aa980c6af57a5a0c31d52f19d93af1` |
| `passages_clean_new_quarantine.parquet` | 隔离池（`925` 行，含完整 `rejection_reason`，不进报告 ZIP） | `91b724452689be40f49ebcecbf636edb3ccf3ff784e06926af5a02c5a80ac0d6` |
| `admission_manifest.json` | 准入门禁清单（`admission_status = "ADMISSION_PENDING"`, `no_training_authorized = true`） | `7546d6348191108c0f733d7e4e0d7ae033b56e51a0b8e54a961fec0eb2d1d5d9` |
| `rejection_summary.json` | 57 项规则交集、瀑布计数与互斥守恒证据 | `2301695a96c15c727bd9cd5036aa0762b268cc4cce79e28972b86c01b820f1a8` |
| `source_provenance.json` | 源版本、伴随文件与 26→18 模型别名映射表 | `deb8e20e72b293a9f4c84f86e0e2d64a5011d16c2d40ee8215f848926269721d` |
| `prompt_group_stats.json` | 分区平衡、词长/路由分布与跨源哈希重合统计 | `58cf7645031c9450f3c64cb8cc29c64f3c417074805b9ba4cc1ccea97fbdc0bb` |

---

## 3. A2 合规与准入门禁核查结论：`ADMISSION_PENDING`

遵循「只认原始一手证据、不用传闻填补、不把 GitHub 仓库或第三方 CC BY 4.0 自动等同于上游条款豁免」原则，本轮对 4 类合规资料逐项核查结果如下：

| 核查维度 | 实测一手证据状态 | 具体发现与缺失项 |
|---|---|---|
| **1. Kaggle 竞赛完整 Rules（§2.6）与 Overview** | **UNVERIFIED（阻断）** | 公开检索摘要指出外部数据须对所有参赛者免费公开可用，但未登录直接请求 `kaggle.com/competitions/name-that-llm/rules` 返回 **HTTP 404**，无法核验 §2.6 外部合成数据与获奖许可完整正文。 |
| **2. Kaggle Discussion #752084（主办方说明）** | **UNVERIFIED（阻断）** | 直接请求 `.../discussion/752084` 返回 **HTTP 404**；本机归档的 `autoresearch-arena`（2026-11-25 至 11-30）记录该贴标题为 *"Open rules questions in one place: generated data (§2.6), Benchmarks quota, winner licence, test-time..."*，且截至 11 月 25 日仍有关键问题未获官方正文答复（含 `gemini-3.7-flash` 10 月 8 日被 Google 重路由至 `3.8` 的官方身份疑问）。严禁以二次摘要替代主办方原文。 |
| **3. 原发布者数据卡、许可证与原始 API 证明** | **MISSING_LOCAL / UNVERIFIED（阻断）** | 检索摘要显示 `prvsiyan/prvsiyans-extended-name-that-llm-dataset` 在 Kaggle 标示 CC BY 4.0，但直接访问 Kaggle 数据集页返回 **HTTP 404**；本机 `rohanexploit` 副本缺少 `LICENSE`、数据卡、`provenance.jsonl` 与 `provenance_summary.json`，且无法本地核验本机 `passages_clean.csv`（`502653b8...`）与 Kaggle 现行公开版本是否逐字节一致。 |
| **4. 六家上游模型提供方 API Terms（Anthropic / OpenAI / Google / Zhipu / Moonshot / Alibaba Qwen）** | **UNVERIFIED（阻断）** | 沿用并复核 R03/R05A 法律分离结论：第三方数据集 CC BY 4.0 不能豁免上游 API 条款；除 Anthropic 公开文档明确允许非竞品窄分类器外，OpenAI/Google 竞品/相似模型输出限制条款以及全部 6 家提供方对“按 Kaggle 规则公开再分发生成文本数据集”的条款授权均仍缺明确书面豁免或人工法律签核。 |

### 解除 `ADMISSION_PENDING` 仅需补齐的具体证据清单（回报 Controller）
1. 人工/登录核验并留存 `kaggle.com/competitions/name-that-llm/rules`（特别是 §2.6）与 Discussion `#752084` 的原文定论（明确 `passages_clean:new` 中已剔除 `kaggle_proxy` 后的 137 组直连/OpenRouter 子集符合竞赛规则，并确认 `gemini-3.7-flash` 版本归属无争议）。
2. 核验 `prvsiyan/prvsiyans-extended-name-that-llm-dataset` 原始 Kaggle 页面许可证、数据卡、`provenance_summary.json` 及文件 SHA-256 与本机 `502653b8...` 一致。
3. Controller / 用户对六家上游提供方输出用于 18 类归因分类器训练及合规边界作出明确书面批准，并更新 `admission_manifest.json` 全部门禁字段为 `VERIFIED` / `GRANTED`（`no_training_authorized = false`）后，即可一键解除门禁进入 A3。
