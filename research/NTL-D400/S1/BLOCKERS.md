# WhatsLLM · NTL-D400-S1｜A 库版本身份核查与阻塞分析（`BLOCKERS.md`）

- **状态标记**：`WAITING_A400` · `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0`
- **A400 宽表快照**：`data/anyrouter/reslut/first400_all_models_merged.csv`（SHA-256 `3d15b4f28667e7ad693cc2c6e63b5dfd42de9ba2755f065f49cb52a38fdf9c83`，与 R2 交接一致，无更新快照）
- **18 版完整且已准入题数 `N`**：**`0 / 400`**（但本机已有全 18 版文本覆盖的题数高达 **`354 / 400`**，其中 **`348` 题** 5 个 Claude 全在原库 `O` + 13 个非 Claude 全在宽表，**`6` 题** 4 个 Claude 在 `O` + `claude-opus-5` 在 OpenRouter 结果表 + 13 个非 Claude 全在宽表）
- **配套机器可读表**：`A400_BY_MODEL.csv`（18 版严格互斥主状态 + 四类状态分列 + 重叠原因列）

---

## 1. 现场核对 R2 交接数字（全项核实一致）

| 核对项 | R2 回执所述 | 本机现场实测 | 核验状态 |
|---|---:|---:|---|
| 宽表非空格数（`first400_all_models_merged.csv`） | 5,157 | **5,157**（100% 唯一正文哈希） | `MATCH` |
| Claude 原库 `O` 覆盖缺格数（`ntl_18model_passages.parquet`） | 1,993 | **1,993**（`\|O∩W\|=0, \|O∩M\|=1,993`） | `MATCH` |
| 归档 `A` 覆盖键数（`nonmissing_successes_archive.csv`） | 1,199 | **1,199**（`\|A∩W\|=0, \|A∩M\|=1,199`，1 同文 / 1,198 异文） | `MATCH` |
| 7 个宽表已填 `claude-opus-5` 来源 | `openrouter_anthropic_results.csv` | **7/7 原字节精确匹配** | `MATCH` |
| 非 Claude 50 个缺格拆分 | 45 质量拒收 + 5 结局未知 | **45 质量拒收 + 5 结局未知**（分布于 **46 道题**） | `MATCH` |
| 18 版正式准入完整题数 | 0 / 400 | **0 / 400** | `MATCH` |

---

## 2. 全局阻塞 vs 单项阻塞（不重复累加，精确区分联合阻塞）

全表 `400` 题（`7,200` 格）中，**仅 `46` 题存在真实文本缺口（`50` 格缺失）**，其余 **`354` 题**已在本机凑齐全部 18 版文本；当前 `N = 0 / 400` 的根本原因在于 **4 项全局凭证阻塞同时卡住全部 400 题**：

| 阻塞编号 | 阻塞类型 | 直接受影响格数 | 单独卡住完整题数 | 是否与其他全局阻塞联合卡住全 400 题 | 根因摘要 |
|---|---|---:|---:|---|---|
| **G1** | 新生 5,157 格受控官方边界排除证明缺失 | 5,157（+ 2 跨 block 题） | **400 / 400** | **是（与 G2/G3/G4 联合卡住 400 题）** | R03 单向官方防重门于 `2026-12-07` 冻结，仅检验过 `ntl_18model_passages.parquet`（A400 已排除全部 107 R03 隔离题），但 `2026-12-11..13` 新采的 5,157 格从未经过受控官方边界查重；Dev50 投影无原题面文本；另有 2 题与 `other_13models` 存在跨 block 重复待裁决。 |
| **G2** | `gemini-3.7-flash` 服务版本身份未证（`2026-10-08` 重路由后） | 397（+ 3 缺格） | **400 / 400** | **是（与 G1/G3/G4 联合卡住 400 题）** | 全部 397 格于 `2026-12-11..12` 采集，晚于 Google Developer API `2026-10-08` 将 `gemini-3.7-flash` 自动路由至 `3.8-flash` 的公告；本地 9 列结果表未留存每行 `route_provider`、`served_model` 或 OpenRouter `generation_id`，**当前可证实行数 = `0 / 397`**。 |
| **G3** | 逐格路由 / 真实返回版本 / `finish_reason` / 采样一致性回执缺失 | 4,757（OpenRouter 3,557 + GLM 800 + 原生 Kimi 400）+ Qwen 400 缺行级 `finish_reason` | **400 / 400** | **是（与 G1/G2/G4 联合卡住 400 题）** | 6 张本地结果 CSV 均为 9 列结构，不含 `route_provider`/`served_model`/`finish_reason`/`temperature`；且宽表内仍残余 **27 格 `<70` 词短答**（`gemini-3.1-pro-preview` 14 格 `[61..69]` 词、`gemini-3.6-flash` 13 格 `[16..69]` 词）未经截断核验。 |
| **G4** | 本地研究与比赛用途正式授权未签（含原 Claude 库 `O` 与 6 厂条款） | 7,150（全量有文格） | **400 / 400** | **是（与 G1/G2/G3 联合卡住 400 题）** | 原 Claude 库 `O`（`1,993` 格，CC BY 4.0）仍为 `PRESENT_UNVERIFIED`；Kaggle Rules §2.6、Discussion `#752084` 与 6 家上游 API 条款对比赛使用资格尚未完成一手签核。 |
| **D1** | 非 Claude 50 个真实缺格（45 质量拒收 + 5 结局未知） | 50 | **46 / 400** | 与 G1–G4 重叠于这 46 题；解除 G1–G4 后单独卡住最后 46 题 | 42 题缺 1 版、4 题缺 2 版；全部 5 条 `outcome_unknown` 在本地所有结果表与归档中均为 `0` 匹配且无 `request_id`。 |
| **D2** | 7 个 `claude-opus-5` OpenRouter 独立补采格与原库 `O` 异源 | 7 | **7 / 400**（其中 1 题与 D1 重叠，净余 **6 题**） | 若仅准入原库 `O` 而暂缓 OpenRouter 7 格，单独卡住 6 题 | 7 格与原库 `O` 互斥，均来自 `openrouter_anthropic_results.csv`，无单条路由与 `finish_reason` 回执。 |

> **联合阻塞汇总（不重复累加）**：
> - **400 / 400 题**同时被 `{G1, G2, G3, G4}` 联合阻塞；
> - 若解除 `{G1, G2, G3, G4}`（零新 API 生成），立即可释放 **`348` 题**（全部 5 Claude 来自原库 `O` + 13 非 Claude 齐备；扣除 2 题跨 block 重复待裁决后为 **`346` 题**），若同时核准 7 格 OpenRouter `claude-opus-5` 则升至 **`354` 题（扣除跨 block 2 题后为 `352` 题）**；
> - 剩余 **`46` 题**被 `D1`（50 缺格）阻塞。

---

## 3. 按模型族深度核查结论（§2 第 2–4 项）

### 3.1 Gemini 3.7 Flash vs 3.8 Flash（最高优先级版本风险）

- **官方路由变更事实**：Google Gemini API Changelog（`2026-10-08`）已正式弃用 `gemini-3.7-flash`，Google AI Studio / Developer API 对 `gemini-3.7-flash` 的请求会自动路由至 `gemini-3.8-flash`；Google Cloud Vertex AI 与 OpenRouter（`google-vertex` 承载方）单独列出 `3.7-flash`，但平台产品页不能证明历史单次服务版本。
- **本机实测证据**：
  - 采集窗口：`data/anyrouter/log/usage.csv` 显示全部 OpenRouter 批采集发生于 **`2026-12-11T18:54Z` 至 `2026-12-12T16:18Z`**（晚于 `2026-10-08` 两个月）。
  - 错误日志线索：`data/anyrouter/log/gemini/errors.jsonl` 在 3 条常规批次失败事件中记录了 `route_provider = "google-vertex"`、`privacy_mode = "data_collection_deny_no_zdr_flag"`（符合本地安全契约 `allow_fallbacks=false`），但同日志中 45 条 `20261212T161638Z_quality_audit` 记录明确标注 `privacy_mode = "historical_route_not_retained"`、`route_provider = ""`。
  - 文本级核对：397 条 `gemini-3.7-flash` 与 398 条 `gemini-3.8-flash` 原字节完全相同的文本交集为 **`0`**，但文本不同不足以证明上游非 3.8 采样！
  - **严格裁决**：本地 `openrouter_google_results.csv` 缺 `generation_id`、`route_provider`、`served_model`、`finish_reason`，故 **`gemini-3.7-flash` 当前可证实服务版本行数 = `0 / 397`**。若后续回执证实返回 3.8，严禁作为 3.7 入训，也不自动搬入 3.8 补空。

### 3.2 Claude 5 版本（原库 `O` vs 归档 `A` vs 7 格 OpenRouter）

- **原库 `O`（`1,993` 格）**：`reproduction/data/n02-fast-smoke/ntl-18-model-corpus/README.md` 与 `stats.json` 记载 `claude_5models` 块于 **`2026-11-02`** 经 **Anthropic Messages API** 生成（作者声明原创 40 领域×77 主题 Prompt，未发送任何竞赛训练/测试文本，**CC BY 4.0**，同时提示遵守提供方 ToS）。`claude-opus-5`（中位 `154` 思考 token）与 `claude-fable-5`（中位 `28` 思考 token）启用思考，`opus-4-6 / opus-4-8 / sonnet-5` `think_tokens = 0`。R03 单向边界门已排除全部 107 道隔离题（A400 命中 `0`）。当前缺项：正式本地研究/比赛准入签核与跨 block 2 题裁决。
- **归档 `A`（`1,199` 格，`nonmissing_successes_archive.csv`）**：全部落入缺格 `M`，与原库 `O` 仅 `1` 格同文、`1,198` 格异文；按原库优先规则继续**整批隔离留作渠道对照**，绝不与 `O` 混入同一格，绝不按分类分数或长度选优。
- **7 格 OpenRouter `claude-opus-5`**：7/7 与 `openrouter_anthropic_results.csv` 原字节一致，但无单条路由/版本/`finish_reason` 元数据，保留独立隔离。

### 3.3 GLM、GPT、Kimi、Qwen 批次核查

| 模型族 | 宽表有文 | 已知批次与参数证据 | 缺失凭证 / 风险 |
|---|---:|---|---|
| `glm-5.3` / `glm-5.3-flash` | 400 / 400 | 100% 匹配 `glm_all_results.csv`；两版间 `0` 重复文本；`CODEX_CONTEXT_AND_SAFETY.md` §2.6 记载两模型分别用独立 key 发送原始单条 `user` 提示词、零历史。 | 本地无 GLM 采集脚本或请求日志，**无法从磁盘证实两版是否使用了完全相同的 system prompt / temperature / max_tokens 与 `finish_reason`**。 |
| `gpt-5.5` / `5.6-luna/sol/terra` / `gpt-6-astra` | 400 / 400 / 399 / 399 / 400 | 1,998 格 100% 匹配 `openrouter_openai_results.csv`；`openai/errors.jsonl` 显示 `route_provider="openai"`、`data_collection_deny_no_zdr_flag`。 | 无逐格 `generation_id` / `served_model` / `finish_reason` / 是否有工具封装或别名回退的实证；`sol` 1 格 `IncompleteRead`、`terra` 1 格 `inflight` 均为 `outcome_unknown`（无 `request_id`，本地 CSV 0 匹配）。 |
| `kimi-k3` | 400 | 100% 匹配 `kimi_k3_results.csv`；`log/kimi/usage_cny.csv` 证实前 400 题来自 `2026-12-12` 原生 Moonshot 中国区 API 批（`reasoning_effort=high`, `max_completion_tokens=768`；批 1 初试 `512` 失败后改 `768`）。 | 仅存批次聚合 `usage_cny.csv`，无前 400 题逐行 `finish_reason` / 截断回执（`openrouter_requests.csv` 与 `modal_fill_requests.csv` 覆盖后段行，A400 内为 `0` 行）。 |
| `qwen3.8-max` | 400 | **本机批次凭证最完整**：`qwen_batch_run_20261213/manifest.json` 显示覆盖 1–400 行的 **40/40 批次全部 `completed`**（`2026-12-12T21:32..21:38Z`），`400/400` 成功、`0` 失败、`0` `usage_missing`，原生北京 Batch API，`max_completion_tokens=8192`，单条原始 `user` 消息、无 system/历史，总计费已结清。 | 本地仅保存 `inputs/` 与 `manifest.json`，未留存原始 `outputs/*.jsonl` 逐行 `finish_reason`；仍缺受控边界查重与正式准入签核。 |

### 3.4 50 个非 Claude 缺格（45 质量拒收 + 5 结局未知）与 27 个残余短答

- **45 个质量拒收缺格**：`gemini/errors.jsonl`（`run_id = 20261212T161638Z_quality_audit`）证实全部 45 格（`3.1-pro`: 20、`3.6-flash`: 21、`3.7-flash`: 2、`3.8-flash`: 2）均因同一规则拒收：**`"Excluded from mergeable results: <16..69> words for a prompt asking about 100 words; minimum accepted is 70."`**（其中 `3.6-flash` 另有 1 条重复尝试因 `finish_reason=length` 截断）。
- **宽表内新发现 27 个残余 `<70` 词短答**：实测宽表内仍留有 `14` 条 `gemini-3.1-pro-preview`（`61–69` 词）与 `13` 条 `gemini-3.6-flash`（`16–69` 词，含 `16` 词和 `25` 词异常短文）未在质量审计中被剔除，须与 `finish_reason` 一并核查是否截断。
- **5 个 `outcome_unknown` 缺格**：`gemini-3.1-pro-preview` (1)、`gemini-3.6-flash` (1)、`gemini-3.7-flash` (1)、`gpt-5.6-sol` (1)、`gpt-5.6-terra` (1) 均无 `request_id`，在本地全部结果 CSV 与归档中均为 **`0` 匹配**；严格维持 `outcome_unknown`，禁止自动重试或计入请求队列。

---

## 4. 最省力的前三个解阻动作（按可释放的完整题数排序）

| 排序 | 动作 | 解决类别 | 预计释放完整 18 版题数 | 预估新增费用 | 说明 |
|---|---|---|---:|---:|---|
| **1** | **受控本地边界查重 + 原库 `O` 与跨 block 2 题签核** | 已有本地记录 / 受控流程可解 | 与动作 2 联合解锁 **`346–352` 题**（单靠本项无法单独释放，须配动作 2） | **`$0.00`** | 对 5,157 新生成文本运行受控单向官方边界防重门（不打开 `train.csv`/Holdout/Lockbox 原文），裁决 2 道跨 block 重复题，并由 Controller 签署 `ntl_18model_passages.parquet`（`O`）及本地研究用途许可。 |
| **2** | **导出历史批次/供应商凭证（重点验证 `gemini-3.7-flash` 真实服务版本）** | 需用户提供既有平台原始凭证 | 与动作 1 联合直接释放 **`346–352` 题**（立刻满足 S1 `D50 / D100 / D200` 全档！） | **`$0.00`** | 从 OpenRouter 历史账单/Activity 导出 `2026-12-11..12` 逐条 `generation_id / provider / model / finish_reason` 核实 `gemini-3.7-flash` 确由 `google-vertex` 原版服务（非重路由 `3.8`）及 `gpt-5.6` 无回退；补充 GLM 采集脚本/日志证实两版采样参数一致；补充 Qwen 批输出 `finish_reason` 摘要。 |
| **3** | **仅在动作 1–2 通过后，定点处置 46 道残缺题的 50 个缺格（+ 核查 27 个短答）** | 5 格查账单确认后裁定；至多 45–50 格确需重新生成 | 将完整题数从 **`346–352` 推升至 `398–400` 题**（解锁 `D400` 与原 `R12`） | **估算 `~$0.40–$1.20`（仅估算，本单严禁执行！）** | 仅涉及 48 个 Gemini 缺格 + 至多 2 个 GPT 缺格（仅在确认未落盘且获批后）；若动作 2 发现 `gemini-3.7-flash` 实际被路由至 `3.8`，则严禁盲目重采，须先确认真 `3.7-flash` 端点。 |
