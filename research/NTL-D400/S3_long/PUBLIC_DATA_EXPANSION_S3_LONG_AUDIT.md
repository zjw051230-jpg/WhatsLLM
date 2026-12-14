# NTL-D400-S3 Long｜公开数据集扩充与独立核验报告（`PUBLIC_DATA_EXPANSION_S3_LONG_AUDIT.md`）

- **状态标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0` · **纯只读公开页核验（零登录、零下载、零混入 A400 或 P137）**
- **核验范围**：本轮通过只读浏览器实测核查 `https://www.kaggle.com`（零受阻域名），重点深挖 `prvsiyan` v14→v15 变更、`davidpiln/ntl-vertex-gemini-gen` v2 及近期新增的 `Name That LLM` 公开数据集，完整清单见 [PUBLIC_DATA_CANDIDATES_S3_LONG.csv](PUBLIC_DATA_CANDIDATES_S3_LONG.csv)。

---

## 1. 现有候选 `P137`（`prvsiyan`）的最终核实与透明披露

1. **v14 与 v15 增量核实（已证实零新增题组）**：Data Card 与 `CHANGELOG.md` 明确记录 Version 15（`2026-12-08`）**仅新增 `stylometry_features.csv` 与 `build_stylometry.py`**，`passages.csv`（15,226 行）与 v14 逐字节相同；本机已验真的 `passages_clean_new_candidate.parquet`（SHA-256 `e03e9d9e...`）仍精确覆盖全部 **`137` 组完整 18 版（`2,466` 行）**，跨 R03/R05B 严格只计一次，严禁补入 A400。
2. **许可冲突原文核实**：Data Explorer 30 个文件中**无独立 `LICENSE` 文件**；Data Card「License and known limits」明文披露：新鲜 Kaggle 元数据标 `CC BY 4.0`，但继承 README 称重构训练提示词仍为 `CC BY-SA 4.0` 且 v4 变更日志曾改为 `CC BY-SA 4.0`，且各模型厂商输出条款未独立核查。因此 `P137` 在上卡前**必须由 Controller 书面签核本地研究许可**。
3. **上游词长与筛选依赖披露**：`P137` 逐 `prompt × model` 从官方 `train.csv` 词数直方图 `[40, 250]` 独立抽样 `target_words`（每题 14–18 个不同目标词数，类均值 `106.52–123.55`），并经 `passes_funnel`（与竞赛语料共享 8-gram `<3`，实测 `0`）筛选；如实披露其残余词长与选择依赖，结果仅解释该公共配方下的对照，不可替代 A400。

---

## 2. `davidpiln/ntl-vertex-gemini-gen`（v2）深挖结论

- **元数据与溯源**：Version 2（`2026-10-28`），`8.46 MB`（`passages.csv` 4,900 行 + `prompts.csv` 2,300 行 + `README.md`），声明 `CC BY 4.0`（无独立 `LICENSE` 文件）。全部 4,900 行（`gemini-3.7-flash` 2,450 + `gemini-3.8-flash` 2,450）经 **Google Cloud Vertex AI GA `generateContent`** 实采，`model_version == requested` 且 `finish_reason == STOP`，完整提供原题 `prompt` 与 `user_message`。
- **设计与分布注意点**：Arm A（300 题）+ Arm C（2,000 题）为 `gemini-3.1-pro-preview` 拟写新题，Arm B（150 题）复用公开通用请求；每题共享同一个从 `train.csv` 词数分布抽样的目标词数 `N`；经 `>=2` 8-gram 过滤；README 透明披露破折号（em dash）占比约 **9–17%**（官方训练语料 `<1%`）。
- **定位判断**：仅覆盖 2 个 Gemini 版本，不能替代 18 类完整面板；但与新发现的 `c0nn1e/ntl-gemini-37-38-flash-matched-pairs`（v3，`2026-11-28`，`CC BY-SA 4.0`，8,748 行 Vertex AI 配对，含 3,418 对无破折号配对）共同构成极佳的 **Gemini 3.7 vs 3.8 同题同渠道诊断面板**（仅在未来另获许可时启用）。

---

## 3. 新发现的高溯源公开数据集排序（仅备案，本轮不下载不入训）

按**真实服务版本可验证性 + 原题可恢复 + 许可清晰度 + 独有增量潜力**排序，最值得未来评估的三类新公开源为：

1. **首选全 18 类直采源：`alisheryusufov/name-that-llm-13k-api-responses-with-provenance`**（v1，6 天前，`30.12 MB`，**`CC BY 4.0` 且附带独立 `LICENSE.txt`**）：覆盖全部 18 类（13,141 行 / 1,997 题 / 1,687 谱系簇），附原题与系统提示，带逐行 `provenance.csv`（记录具体承载方、请求/返回模型 ID、推理设置，并显式标出 628 条第三方 Bedrock Claude 风险行）。若未来 Controller 批准扩充公开池，这是许可最清晰、溯源最细的新增全量候选（下载前须做跨 R03/P137/A400 严格去重）。
2. **首选稀缺类补齐源：`coltondowning/ntl-panel-completion`**（v9，4 天前，`2.64 MB`，**`CC0: Public Domain`**）：专补 `gemini-3.7-flash`（+1,134）与 `qwen3.8-max`（+611），补全 1,467 组 Open Pool 18 类面板，逐行核验 `gen_served_model == requested`（0 失配）且恢复原题与词数要求。
3. **参考大池与包装风险警示**：`crtproduction/name-that-llm-open-pool`（v22，348k 行，已单独隔离未验证 3.7 至 `gemini37_unverified.parquet`）、`ystsuji/ntl-stage1-pool-union-meta`（v16，301k 行）与 `markbarney/ntl-matched-passages-five-models-1k`（v4，12.9k 行）均属 `CC BY-SA 4.0` 且混合 CLI/Codex/API 包装，**须严格遵守 Astra §2.2 跨包装混淆核验规则，绝不直接盲目并池**。

---

## 4. 外部数据 20 拟合唯一建议（二选一，本轮不启动）

- **现状**：A400 今日完整题准入数 = **`0 / 400`**（距 `D200` 尚差 200 题且 OpenRouter 本地缺逐行 `generation_id`）；`P137` 已有 137 组完整 18 版在本机通过技术核验且预锁注册表 [P137_PUBLIC_CONTRAST_REGISTRY.json](../S2/P137_PUBLIC_CONTRAST_REGISTRY.json)（`424942db...`）就绪。
- **唯一推荐方案（待 Route 2 完成后按序审批，本单绝不启动 20 拟合）**：
  - 若在批复前 A400 仍 `< 200` 且 `P137` 本地研究许可获 Controller 签核：**仅提交 `D0 + P100`**（20 拟合，`≈ 4.95` L40 GPU-h，`P50` 关闭）；
  - 若 A400 先通过全部 G1–G4 达到 `≥ 200` 完整题并满足整簇、预算与锁定条件：撤回 `D0 + P100`，改为**仅提交 S1 `D0 + D200`**（`≈ 4.95` L40 GPU-h）。
  - **二者严格互斥、最多提一条，且绝不因 Route 2（`G/B/U/L`）实跑分数而改变外部数据对照设计。**
