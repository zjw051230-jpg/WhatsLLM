# NTL-R03-03｜现有公开数据逐源准入与污染隔离审计（M1）

日期：2026-12-07（Asia/Shanghai）  
审计脚本：`src/whatsllm/audit_public_data.py`（全只读扫描，零源数据修改，零新训练数据集写出，零下载，零 API 调用）  
机器可读工件：`research/NTL-R03/artifacts/{public_data_admission_manifest.json, public_data_sources.csv, cross_source_overlap_matrix.csv}`  
本机隔离哈希索引（不入对外报告包）：`.anti-codex-state/r03_local_artifacts/quarantine_index.json`（1,513,146 bytes，12,339 条隔离行哈希，**零原始正文**）

---

## 1. 审计总览与核心结论

- **盘点范围**：本机实存 **7 个数据文件 / 24 个独立源单元 / 68,642 行** + **6 个伴随 Prompt 文件** + **4 个引用但本机缺失的外部池（`MISSING_LOCAL`）**。
- **准入结果**：**`admit = 0`**，**`exclude = 7`**，**`unresolved = 17`**（**零准入为合法且保守的诚实结论**）。
- **为什么当前零准入**：
  1. 截至 2026-12-07，仍未读到 Kaggle 官方完整 Rules 逐字全文及 Discussion 752084 原帖逐字全文；
  2. 数据集页面的 CC BY 4.0 许可**不能证明**其上游 OpenAI / Anthropic / Google / Alibaba / Z.AI / Moonshot API Terms 允许使用模型输出训练下游分类器；
  3. 公开池内存在严重的跨源重复、Benchmarks 免费配额污染跨源扩散，以及无法在行级核验的来源谱系缺口。
- **零漏网隔离核验**：通过精确/规范化文本等价类 + 跨源及同源 Prompt 文本连通分量传播后，**`unquarantined_linked_official_rows = 0`**、**`unquarantined_benchmark_copies = 0`**。

---

## 2. 跨源重合与污染传播的关键实证发现

| 跨源对（Exact / Normalized 回答重合） | 精确重合行数 | 规范化重合行数 | 审计意义 |
|---|---:|---:|---|
| `dahal_pool_v1:seyit` ↔ `extra_claude` | **4,826** | **4,826** | `dahal` 的 `seyit` 实为 `extra_claude` 子集；且伴随 Prompt 审计证实 `extra_claude` 与 `extra_gpt_gemini` 共用 **430 个规范化 Prompt**！ |
| `dahal_pool_v1:prvsiyan` ↔ `passages_clean:new` | **3,759** | **3,759** | 再次证实公开验证集 `passages_clean:new` 已被 `pool_v1` 大面积吸收，**绝不可作独立测试集**。 |
| `dahal_pool_v1:abdullah` ↔ `extra_gpt_gemini_generations` | **786** | **786** | **100% 重合**（786/786）！证实 `dahal/pool_v1` 内 `abdullah` 全部来自被禁用的 Kaggle Benchmarks Model Proxy 免费配额！ |
| `dahal_pool_v1:prvsiyan` ↔ `passages_clean:proxy_v1` | **498** | **498** | **重大隐蔽污染发现**：498 条 Benchmarks `proxy_v1` 文本潜伏在 `dahal_pool_v1:prvsiyan` 中！ |
| `dahal_pool_v1:prvsiyan_v1` ↔ `passages_clean:proxy_v1` | 0 | **1** | 1 条规范化重复同样源自 Benchmarks `proxy_v1`，已被连通分量传播拦截。 |

### 污染传播汇总（全部 68,642 行）
- **单向官方重合门（固定阈值 0.30 / 25,000 维，零 Lockbox 信息返回）**：精确/规范化命中 **0**，近重复（cosine ≥ 0.30）直接命中 **1,241 行**，经连通分量传播新增隔离 **2,871 行**（合计官方相关隔离 **4,112 行**；未隔离关联行 = **0**）。
- **Benchmarks 配额直接排除与跨源传播**：直接排除 **4,085 行**（`proxy_v1` 516 + `dahal:abdullah` 786 + `extra_gpt_gemini_generations` 2,503 + `extra_gpt_gemini_claude_sessions` 280），经等价类与共享 Prompt 连通分量传播污染 **4,709 行**（主要分布于共享 `seyit` 430 题的 `dahal:seyit` 2,061 行 / `extra_claude` 2,149 行，以及含 `proxy_v1` 副本的 `dahal:prvsiyan` 498 行 / `prvsiyan_v1` 1 行；未隔离副本 = **0**）。
- **总隔离规模**：去重后共 **12,339 条隔离行哈希**记入本机 `quarantine_index.json`（含官方重合、`train_regen`、`new2`、低推理 pilot 及 Benchmarks 直接/传播行）。
- **6 个伴随 Prompt 文件审计**：共核查 `ntl_18model_corpus/prompts.csv`（3,638）、`pilot/prompts.json`（12）、`ref_dataset/prompts.csv`（691）、`extra_passages/prompts.csv`（1,000）、`extra_gpt_gemini/prompts_used.csv`（430）、`reconstructed_prompts/train_prompts_reconstructed.csv`（150）；与 150 条重建训练 Prompt 规范化重合为 0，`extra_claude` 与 `extra_gpt_gemini` 共享 430 题（全部在内存中完成，未写出任何 Prompt 正文）。

---

## 3. 24 个本机实存源单元逐源准入表

> 完整 37 列字段（含文件 SHA-256、词长分位数、换行/Markdown 率、标签映射状态）见 [`public_data_sources.csv`](artifacts/public_data_sources.csv)。所有 24 单元均仅含规范 18 类标签（`n_unmapped_label_rows = 0`，`n_null_label_rows = 0`）。

| # | 源单元 (`source_key`) | 行数 | 覆盖类数 | 唯一题组 | 官方直接 / 传播隔离 | Benchmarks 直接 / 传播 | 总隔离行 | 许可与条款核清 | 处置 (`disposition`) | 核心理由 |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 1 | `dahal_pool_v1:abdullah` | 786 | 8 | 120 | 13 / 34 | **786** / 0 | 786 | `EXCLUDED_BENCHMARKS_QUOTA` | **`exclude`** | 与 `extra_gpt_gemini` Benchmarks 免费配额 786/786 精确重合 |
| 2 | `passages_clean:proxy_v1` | 516 | 12 | 43 | 11 / 37 | **516** / 0 | 516 | `EXCLUDED_BENCHMARKS_QUOTA` | **`exclude`** | Kaggle Benchmarks Model Proxy 免费配额生成 |
| 3 | `extra_gpt_gemini_generations` | 2,503 | 8 | 430 | 24 / 125 | **2,503** / 0 | 2,503 | `EXCLUDED_BENCHMARKS_QUOTA` | **`exclude`** | README 明示由 `abdullah1afify` 用 Kaggle Benchmarks 免费配额生成 |
| 4 | `extra_gpt_gemini_claude_sessions` | 280 | 4 | 70 | 9 / 7 | **280** / 0 | 280 | `EXCLUDED_BENCHMARKS_QUOTA` | **`exclude`** | 同属 `extra_gpt_gemini` 免费配额批次 |
| 5 | `passages_clean:train_regen` | 252 | 18 | 14 | **169 / 83** | 0 / 0 | 252 | `UNVERIFIED` | **`exclude`** | 明确基于官方训练题重建，且 252/252 被官方重合门命中/传播 |
| 6 | `passages_clean:new2` | 144 | 18 | 8 | 4 / 14 | 0 / 0 | 18 | `UNVERIFIED` | **`exclude`** | 重建风格提示（判别 AUC 0.76），换行率 25.0%、Markdown 7.6% |
| 7 | `pilot:low` | 60 | 5 | 12 | 2 / 8 | 0 / 0 | 10 | `UNVERIFIED` | **`exclude`** | 低 reasoning effort 非默认生成分布，偏离竞赛默认设置 |
| 8 | `dahal_pool_v1:willrice` | 10,246 | 13 | 1,000 | 123 / 399 | 0 / 0 | 522 | `UNVERIFIED` | **`unresolved`** | 缺少行级许可/上游 API 条款与完整竞赛 Rules 核清 |
| 9 | `dahal_pool_v1:seyit` | 4,826 | 5 | 1,000 | 90 / 195 | 0 / **2,061** | 2,218 | `UNVERIFIED` | **`unresolved`** | 含 2,061 行共享 Prompt Benchmarks 传播污染 + 条款未核清 |
| 10 | `dahal_pool_v1:lxd` | 4,276 | 13 | 330 | 138 / 272 | 0 / 0 | 410 | `UNVERIFIED` | **`unresolved`** | 上游条款、竞赛 Rules 与行级 provenance 未核清 |
| 11 | `dahal_pool_v1:prvsiyan` | 4,257 | 18 | 269 | 51 / 367 | 0 / **498** | 872 | `UNVERIFIED` | **`unresolved`** | 含 498 行 `proxy_v1` Benchmarks 副本污染 + 条款未核清 |
| 12 | `dahal_pool_v1:alperen` | 3,346 | 9 | 819 | 29 / 55 | 0 / 0 | 84 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 13 | `dahal_pool_v1:semenoff` | 1,892 | 12 | 310 | 46 / 109 | 0 / 0 | 155 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 14 | `dahal_pool_v1:ziyuzhou` | 1,031 | 8 | 120 | 46 / 46 | 0 / 0 | 92 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 15 | `dahal_pool_v1:dophuchung` | 935 | 7 | 80 | 19 / 32 | 0 / 0 | 51 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 16 | `dahal_pool_v1:hailey` | 903 | 12 | 106 | 8 / 48 | 0 / 0 | 56 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 17 | `dahal_pool_v1:kaplinskiy` | 875 | 5 | 200 | 13 / 24 | 0 / 0 | 37 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 18 | `dahal_pool_v1:lucasboesen` | 871 | 8 | 120 | 11 / 22 | 0 / 0 | 33 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 19 | `dahal_pool_v1:keshav` | 498 | 5 | 100 | 8 / 17 | 0 / 0 | 25 | `UNVERIFIED` | **`unresolved`** | 行级许可/上游条款与竞赛 Rules 未核清 |
| 20 | `dahal_pool_v1:prvsiyan_v1` | 198 | 12 | 18 | 5 / 7 | 0 / **1** | 13 | `UNVERIFIED` | **`unresolved`** | 含 1 行 `proxy_v1` 规范化副本污染 + 条款未核清 |
| 21 | `ntl_18model_corpus` | 20,503 | 18 | 3,638 | 266 / 333 | 0 / 0 | 599 | `UNVERIFIED` | **`unresolved`** | 严重类别偏斜（Claude 3.3k vs 他类 300）、窄词长（p10=97, p90=110）、含换行 3.3% + 条款未核清 |
| 22 | `pilot:provider_default` | 288 | 12 | 12 | 10 / 38 | 0 / 0 | 48 | `UNVERIFIED` | **`unresolved`** | 12 题小规模 pilot（含 2 行 Markdown 标记），条款与规则未核清 |
| 23 | `passages_clean:new` | 4,158 | 18 | 231 | 53 / 397 | 0 / 0 | 450 | `UNVERIFIED` | **`unresolved`** | 与 `dahal:prvsiyan` 重合 3,759 行；含 Markdown 2.7%，条款与规则未核清 |
| 24 | `extra_claude` | 4,998 | 5 | 1,000 | 93 / 202 | 0 / **2,149** | 2,309 | `UNVERIFIED` | **`unresolved`** | 与 `dahal:seyit` 重合 4,826 行，含 2,149 行共享 Prompt Benchmarks 传播污染 + 条款未核清 |

---

## 4. 引用但本机缺失的外部池（`MISSING_LOCAL`）

| 源标识 | 说明 | 预期路径（本机不存在） | 状态 |
|---|---|---|---|
| `n09_two_stage_lora_part_two` | N09 后续版本引用的 83,827 行池（与 34,940 行 `pool_v1` 协议不同） | `reproduction/data/dahal/ntl_open_pool.parquet` | `MISSING_LOCAL` |
| `maniceet_openrouter_openai_v2` | `dcw06` 记录的撤回 1,120 行 Benchmarks 配额后的 v2 数据集 | `reproduction/data/maniceet/openrouter_openai_v2.parquet` | `MISSING_LOCAL` |
| `crtproduction_name_that_llm_open_pool` | N01–N08/N10 metadata 引用的公开大池 | `reproduction/data/crtproduction/name-that-llm-open-pool.parquet` | `MISSING_LOCAL` |
| `dhruvtibarewal_nlm_matched_clean` | L24 适配器配套外部池 | `reproduction/data/dhruvtibarewal/nlm-matched-clean.parquet` | `MISSING_LOCAL` |

---

## 5. 预声明 R04 源组折内隔离方案（当前空准入）

已在 `public_data_admission_manifest.json` 固化 `predeclared_r04_source_group_plan`：
- `currently_admitted_groups: []`（R04 默认**纯官方 120-prompt Dev 训练**，零外部源）；
- 若未来某源组通过全部合规门（完整竞赛 Rules + 上游 API Terms + 行级 provenance），仅允许按预声明源组束（`R04_KAGGLE_NEW_NONPROXY`、`R04_CORPUS_NONBENCHMARK`、`R04_DAHAL_NONABDULLAH`，全部键名与 `public_data_sources.csv` 100% 匹配）在**外折**整体检验，按 `SHA-256("NTL-R04-SOURCE-GROUP-FOLD-V1::" + component_id_sha256) mod 5` 将整连通分量绑定折内隔离，并严禁把跨源重复行视作独立样本。
