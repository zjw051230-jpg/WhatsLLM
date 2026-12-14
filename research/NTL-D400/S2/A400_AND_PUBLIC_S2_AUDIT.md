# NTL-D400-S2｜A400 精确题级交集与 137 组公共候选池深度审计

- **状态标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0`
- **机器可读配套**：`A400_S2_EXACT_INTERSECTIONS.json`、`P137_PUBLIC_POOL_AUDIT.json`、`PUBLIC_POOL_S2_AUDIT.csv`

---

## 1. A400 精确题级交集重算（绝不以格数减题数）

对固定宽表快照 `first400_all_models_merged.csv`（SHA-256 `3d15b4f2...`，400 题）联合原库 `O`（`ntl_18model_passages.parquet`）及错误日志逐题计算布尔交集：

| 题级集合定义 | 精确题数 | 说明 |
|---|---:|---|
| 全部 A400 题目 | **400** | 18 版 × 400 = 7,200 格 |
| 本机已凑齐全 18 版非空文本（`O + 宽表`） | **354** | 其中 **348** 题 5 个 Claude 全在原库 `O`，**6** 题 `claude-opus-5` 在 OpenRouter 结果表 |
| 存在 ≥1 个非 Claude 缺格的残缺题 | **46** | **43** 题含质量拒收缺格 + **4** 题含 `outcome_unknown` 缺格 − **1** 题两者兼有 = **46** 精确闭合（对应 50 个缺格） |
| 宽表内仍残余 ≥1 格 `<70` 词 Gemini 短答的题数 | **26** | 对应 27 格（`3.1-pro` 14 格、`3.6-flash` 13 格，1 题两版兼短）；**0 题与 46 残缺题重合，26 题全部落在 348 全-`O` 题内！** |
| 跨 block 重复题（与 `other_13models` 同题） | **2** | 全部落在 348 全-`O` 题内，**0 题与 26 残余短答题重合** |
| **条件洁净上限（若解除 G1–G4，保留 26 短答题）** | **352**（含 OR-7） / **346**（纯原库 `O`） | `354 - 2 = 352`；`348 - 2 = 346` |
| **条件洁净上限（若解除 G1–G4，且按与 45 拒收相同 `<70` 词标准统一剔除 26 题）** | **326**（含 OR-7） / **320**（纯原库 `O`） | `354 - 2 - 26 = 326`；`348 - 2 - 26 = 320`（仍可完整覆盖 S1 `D50 / D100 / D200`！） |

### 1.1 分列口径与“受影响题数 vs 仅修此项今天能多放行几题”

- **今日 A400 三类分列计数**：技术证据齐备数 **`N_tech = 0 / 400`** · 本地研究正式准入数 **`N_admit = 0 / 400`** · 比赛使用资格数 **`N_comp = 0 / 400`**。
- **核心结论**：`G1`（5,157 新格受控官方边界查重）、`G2`（`gemini-3.7-flash` 397 格服务版本证明）、`G3`（4,757 格逐行路由/版本/截断回执）、`G4`（原库 `O` 与 6 厂用途签核）**四项同时卡住全部 400 题**，因此**单修任何一项今天能直接放行的题数均为 `0`**；四项联合解阻后，无需新增 API 采集即可立即释放 **`320–352` 题**。

### 1.2 本地历史记录逐行可回连性核验（回答最高价值问题）

对 `data/anyrouter/` 全目录扫描证实：**当前本地磁盘上无任何可逐行绑定 `first400_all_models_merged.csv` 397 条 `gemini-3.7-flash` 的 OpenRouter `generation_id / served_model / finish_reason` 回执**（`kimi/openrouter_requests.csv` 仅含后段行、在 A400 内为 `0` 行；`gemini/errors.jsonl` 仅记录失败事件，不能证明成功行；`usage.csv` 仅存每百次汇总账单）。其余模型回连性：
- **Qwen3.8-Max**：`qwen_batch_run_20261213/manifest.json` 证实覆盖 1–400 行的 **40/40 批 `completed`**（400/400 成功、0 失败、0 缺用量、`max_completion_tokens=8192`、零 system/历史），但本地未存 `outputs/*.jsonl`，故缺逐行 `finish_reason`；
- **Kimi-K3**：`usage_cny.csv` 证实前 400 题为 `2026-12-12` 原生 Moonshot 中国区批（`reasoning_effort=high, max_completion_tokens=768`），缺逐行 `finish_reason`；
- **GLM-5.3 / Flash**：本地无采集脚本或请求日志，缺两版采样/系统指令一致性实证；
- **Claude 原库 `O`（1,993 格）**：Anthropic Messages API `2026-11-02`（CC BY 4.0），有 `in_tokens / out_tokens / think_tokens`，且已通过 R03 官方边界隔离，仅待 Controller 本地研究签核。

> **已配套导入器**：S2 后端已内置只读校验入口 `--mode audit-receipts`（`s1_receipt_audit.py`），用户只需从 OpenRouter Activity Dashboard 导出 `2026-12-11..12` CSV 及从阿里云百炼控制台下载 40 个已完成 Qwen 批次的 `output_file_id` JSONL（零生成费），即可一键完成逐行绑定与 `gemini-3.7-flash` 真实服务版本自动核验（绝不把证实重路由至 3.8 的行移入 3.8 补空）。

---

## 2. 本机 137 组公共候选池（`P137`）与上游实测结论

已通过只读公开浏览器一手核验 **`prvsiyan/prvsiyans-extended-name-that-llm-dataset`**（HTTP 200，Data Explorer `Version 14 / 163.23 MB / 30 files`，Card 标示 `Version 15`），并将本机 `data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet`（SHA-256 `e03e9d9e...`，与 R03 `passages_clean:new` 同源、严格只计一次）与上游原页逐项核对：

1. **技术溯源完备度远高于今日 A400（`137` 组 = `2,466` 行全部核实）**：
   - 统一生成窗口：`2026-10-17T11:45Z .. 13:31Z`；
   - **`gemini-3.7-flash`（`137 / 137`）**：上游原页与本机 Parquet 双重证实 **100% 经 Google Vertex AI Express mode（`google-genai` SDK 一手直连）生成，逐行验证 `requested_model_id == served_model_id == "gemini-3.7-flash"`、`finish_reason == "STOP"`、有 `response_id`**，明确声明从未走 Developer API / AI Studio / OpenRouter；
   - **Claude 5 版（685 行）**：Anthropic 一手直连（`end_turn`）；**GPT 5 版（685 行）**：OpenAI 一手直连（`stop`，已剔除全部 `kaggle_proxy`）；**GLM / Kimi / Qwen（548 行）**：OpenRouter 严格绑定原厂（`Z.AI / Moonshot AI / Alibaba`，`allow_fallbacks=false`）；
   - **零污染与零重叠**：`2,466 / 2,466` 唯一文本、`0` 截断、`0` 拒答、`max_shared_8grams_comp = 0`、已通过 R03 单向官方边界隔离（0 漏网）、与 A400 原始正文重叠 `= 0`。
2. **必须如实披露的三项局限（绝不隐瞒）**：
   - **局限 A（按 `prompt × model` 抽样目标词长）**：同一 `prompt_id` 下 18 个模型收到的 `(about N words)` 互不相同（每题 14–18 个不同 `target_words`，18 类均值分布 `106.52 .. 123.55` 词），故 `P137` 是**同主题 18 类配对**而非严格同目标长度配对；
   - **局限 B（弱 `train.csv` 统计依赖）**：目标词长 `N` 抽自官方 `train.csv` 词长分布 `[40, 250]`（仅数值，未复制行），`passes_funnel` 剔除了与竞赛正文共享 ≥3 个 8-gram 的文本；`split=="new"` 为原创题面、零训练题重建；
   - **局限 C（许可与条款）**：Kaggle 元数据标 `CC BY 4.0`（卡片自述与历史 v4 `CC BY-SA 4.0` 变更记录存在冲突、Data Explorer 无独立 `LICENSE` 文件，且不豁免 6 厂上游 API 条款）。
3. **新增公开源核查补充**：
   - `davidpiln/ntl-vertex-gemini-gen`（v2，`2026-10-28`，`CC BY 4.0`，`4,900` 行）：纯 Vertex AI 核验 `gemini-3.7/3.8` 二分类诊断源（含 25 条重建训练题示例风格参考，不能组 18 类，仅留作未来 3.7/3.8 专项诊断）；
   - `olegzholobov/name-that-llm-response-corpus`（v1，`397 MB`）：含 `1,902` 组 18 类宽表且无 `train.csv` 词长抽样，但来源路由未认证且许可混杂（`Other`），继续隔离仅作索引。
4. **独立对照价值判断**：在 A400 尚待用户导出历史凭证的当下，`P137` 是**唯一已在本地通过 R03 边界隔离且具备 137/137 Vertex 3.7 逐行版本证明的 18 类完整池**，可直接支持独立的公共数据等预算对照 **`P100 vs D0`**（100 组 / 1,800 独有外部行，4× 轮换；严格单列，绝不填进 A400 或冒充 `Dk` / `B-Public vs A400`），仅待 Controller 签署本地研究使用许可与训练/计分授权。
