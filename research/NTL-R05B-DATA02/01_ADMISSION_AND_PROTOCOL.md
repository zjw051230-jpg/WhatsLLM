# NTL-R05B-DATA02 — 第一批公开数据准入证据、范围界定与冻结实验协议（`01_ADMISSION_AND_PROTOCOL.md`）

> **日期**：2026-12-09（北京时间）  
> **本地科研训练范围状态**：**`ADMITTED_LOCAL_RESEARCH_ONLY`**  
> **正式竞赛提交/再分发范围状态**：**`NOT_SUBMISSION_CLEARED`**（严格禁止将本轮任何工件直接纳入正式 Kaggle 竞赛提交候选或对外再分发）

---

## 1. 原始冻结清单与 DATA02 新增范围清单（严格不改写历史）

| 清单文件 | 角色与状态 | SHA-256 | 是否变动 |
|---|---|---|---|
| `research/NTL-R03/artifacts/public_data_admission_manifest.json` | 冻结 R03 全源审计基线（`admit = 0`） | `8e8b23d61d028c934cadc633cad96bca7e59e3bce9e8eceed4e823eca5d64617` | **原样不变** |
| `data/curated/NTL-R05B-DATA01/admission_manifest.json` | 冻结 DATA01 候选清洗清单（`ADMISSION_PENDING`，`no_training_authorized = true`） | `7546d6348191108c0f733d7e4e0d7ae033b56e51a0b8e54a961fec0eb2d1d5d9` | **原样不变** |
| `data/curated/NTL-R05B-DATA02/admission_manifest_data02_research.json` | **DATA02 新增双范围准入清单**：明确分列 `local_research_scope_status = ADMITTED_LOCAL_RESEARCH_ONLY` 与 `competition_submission_scope_status = NOT_SUBMISSION_CLEARED` | 见 `artifacts/acceptance_check.json` | **本轮新增** |

---

## 2. 集中只读一手证据核查结论（2026-12-09 实测）

通过只读公开网页核验（未登录、未改账号配置、未新建 API key、未付费、未绕过任何访问控制，4 个 Kaggle 页面全部实测 `HTTP 200`）与本机候选 Parquet 遥测逐行核对，形成以下四项最小一手证据：

### 2.1 原发布者版本、公示许可与镜像一致性
- **一手源**：`https://www.kaggle.com/datasets/prvsiyan/prvsiyans-extended-name-that-llm-dataset`（标题 `prvsiyan's Extended Name That LLM Dataset`，`Version 13`，更新日期 `2026-11-11`，总大小 `158.65 MB`，15 个文件）。
- **精确许可**：元数据侧边栏与正文 `License and provenance` 节均明确声明 **`Attribution 4.0 International (CC BY 4.0)`**。文中解释了二手论文（`jdpv16n4_1.pdf` / Version 4）提及 `CC BY-SA 4.0` 的原因：仅 `train_regen` 拆分的 150 条重构提示词正文源自 `pjmathematician/ntl-train-prompts-reconstructed` 并保留 `CC BY-SA 4.0`，而 **`split=new` 的提示词与模型回答文本全部由 `prvsiyan` 独立创作并以 `CC BY 4.0` 发布**（本轮候选池严格仅取 `split=new`，含 `0` 条 `train_regen`）。
- **镜像对照**：Kaggle Data Explorer 列示 `passages_clean.csv` 大小为 **`7.52 MB`**，与本机镜像 `downloads/.../rohanexploit-kaggle-name-that-llm-top20/data/ref_dataset/passages_clean.csv`（`7,519,791` bytes = `7.52 MB`，SHA-256 `502653b8...`）吻合；同时诚实记录本机 `rohanexploit` GitHub 镜像仓库（API 核实 `license: null`）缺少 Kaggle V13 托管的 `provenance.jsonl`（`126.72 MB`）与 `provenance_summary.json`（`23.13 kB`），故镜像逐字节原站一致性仍列为竞赛提交范围未决项，不强行标记为 `VERIFIED`。

### 2.2 18 类模型版本、非 Proxy 路由与 `gemini-3.7-flash` / `gpt-5.5` 专项核查
- **唯一候选资产**：`data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet`（SHA-256 `e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b`），严格包含 **`137` 个 18 类完整题组 = `2,466` 行（每类精确 `137` 行）**，已排除全部 `767` 行不完整组与 `925` 行风险隔离数据（含全部 `562` 行 `kaggle_proxy` 与全部 R03 官方重合隔离行）。
- **18 类路由遥测实测（2026-10-17 生成）**：
  - Anthropic 5 类（各 137 行）：`provider_route = anthropic`（`Anthropic (first-party API)`）；
  - Google 4 类（各 137 行）：`provider_route = google`（`Google Vertex AI express mode (google-genai SDK, first-party)`）；
  - OpenAI 5 类（各 137 行）：`provider_route = openai`（`OpenAI (first-party API)`），其中 `gpt-5.5` 全部为固定日期快照 **`gpt-5.5-2026-04-23`**；
  - OpenRouter 4 类（`glm-5.3`、`glm-5.3-flash`、`kimi-k3`、`qwen3.8-max`，各 137 行）：`provider_route = openrouter`（原数据卡声明锁定各模型原厂 lab `Z.AI / Moonshot AI / Alibaba` 且 `allow_fallbacks: false`，其中 `qwen3.8-max` 为固定日期 **`qwen/qwen3.8-max-0902`**）。
- **`gemini-3.7-flash` 专项澄清**：
  - `prvsiyan` 原数据卡明确写明：*"`gemini-3.7-flash` comes only from Vertex AI (its `model_version` was checked on every call); the Developer API / AI Studio / OpenRouter name serves Gemini 3.8 since 2026-10-08."* 本机 137 行 `gemini-3.7-flash` 全部经 Vertex AI express mode，零 AI Studio / OpenRouter / proxy；
  - Kaggle 官方 Staff（`MartynaPlomecka`，Discussion `#752084`）明确回复确认：*"The `gemini-3.7-flash` passages were generated before 2026-10-08 and were not rerouted to `gemini-3.8-flash`."*
  - 仍如实保留说明：`requested == served` 系发布者记录元数据而非本机直连回执，且 `train_vs_dataset_stats.csv` 提示存在已知语域差异（如 `gemini-3.7-flash` 破折号使用率 `0.277 vs 0.007`、`kimi-k3` 弯撇号 `0.023 vs 0.558`）。

### 2.3 Kaggle 竞赛规则与官方 Staff 裁定原文核实
- **Overview**（`.../overview/description`）：明确允许 *"Freely & publicly available external data is allowed, including pre-trained models"*。
- **Rules**（`.../rules`）：§1.6 获奖许可 `CC-BY 4.0`（§2.5 要求获胜代码采用 OSI 开源许可，且 §2.5.a 明确规定若使用的输入数据/预训练模型许可不兼容则无需对该数据/模型授予开源许可）；§1.7 竞赛数据 `CC BY-SA 4.0`；§2.6.a 允许使用对所有参赛者免费公开平等可获取的外部数据。
- **Discussion `#752084` 官方 Staff 回复（`MartynaPlomecka`, Kaggle Staff）**：明确裁定 *"Existing public community datasets on Kaggle are fine to train on."* 与 *"Public community datasets on Kaggle (including those generated via the proxy) are fine to train on."*

### 2.4 上游提供方条款与双范围分离结论
- `prvsiyan` 数据卡提示输出在各提供方 API 条款下生成，部分提供方限制用输出构建“竞品模型”。本轮训练的是**本地非生成式、窄任务 18 类作者归因分类器**，不构建通用生成大模型、不蒸馏生成能力、不对外再分发文本或模型权重、不作 Kaggle 竞赛提交；结合原数据集 `CC BY 4.0`、Kaggle 官方规则与 Staff 确认以及用户本地研究训练授权，本地科研对照范围具备充分合理依据（**`ADMITTED_LOCAL_RESEARCH_ONLY`**）。
- 鉴于上游 6 家提供方对商业/获奖参赛提交的条款边界及本机缺失 `provenance.jsonl` 尚未完全核销，正式竞赛提交资格严格保持 **`NOT_SUBMISSION_CLEARED`**，并在代码门禁、全部 3 份 OOF Parquet schema metadata、全部 15 份 `model_state.json` 及清单中硬编码打标，旧的默认生产门禁（`COMPETITION_SUBMISSION`）自动拒收该清单。

---

## 3. 冻结实验协议（`research/NTL-R05B-DATA02/protocol_config.json`）

- **评估基准**：冻结 R03 官方 5 折 Dev（`2,159` 行 / `120` prompt / `[432, 432, 432, 432, 431]`，canonical split SHA-256 `03b280a6...`），Lockbox（`540` 行 / `30` prompt）保持严格封存；**禁用任何读取全量官方 `train.csv` 明文的 gate 或扫描**。
- **轨道 1（必做 CPU — `B03_combined_sparse_xrtok_lr`）**：
  - `D0_b03_official`（主对照）：仅用每折官方 80% 训练集（`1,727` 或 `1,728` 行），权重 `1.0`，须与冻结 R04 `B03` 精确逐行对齐；
  - `D1_b03_pub_w05`（主实验）：官方训练折（权重 `1.0`）+ 全部 `137` 组 / `2,466` 行严格外部候选（权重 `0.5`，每折训练 `4,193` 或 `4,194` 行，每类约 `96 + 137 = 233` 条）；按类平衡归一化后，每类总有效质量严格相等且类内官方:外部有效单行权比精确为 **`2 : 1`**；
  - `D1_b03_pub_w10`（非主敏感性对照）：同上但外部权重 `1.0`（类内 `1 : 1`）；
  - 全部词表、跨分词器缩放与分类器严格在各外折训练集内拟合，仅以文本 `text` 为输入，绝不输入来源/路由/日期/题号。
- **轨道 2（`ModernBERT-base`）**：启动前两次实测远端 8×L40（`2026-12-09 02:09` 与 `03:28 CST`）全部 8 卡（GPU `0–7`）均被占用，严格遵循设备安全原则不触碰远端；本机 MPS 参考 R04 `M3` 单折 `722.7s`（D1 五折约 `2.4` 小时），按协议不阻塞 B03，诚实延期。
- **显著性检验**：2,000 次整题（`prompt_id`）配对 cluster bootstrap（`seed = 20261207`），log-loss 采用与 `whatsllm.metrics` 一致的 `float64 eps` 截断规则。
