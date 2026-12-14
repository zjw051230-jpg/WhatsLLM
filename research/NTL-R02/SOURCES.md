# NTL-R02｜可复核来源索引（SOURCES Manifest）

整理时间：2026-12-07（Asia/Shanghai）  
原则：优先引用本机原始证据与 R01 归档；在线检索仅用于补齐规则日期、实时目录与论文/外部仓库信息，均标明访问时间、可读性与证据等级。本索引不含任何凭证、模型权重或他人源代码。

---

## 1. 本机项目与 R01 核心证据（最高优先，只读）

| 编号 | 本机路径（相对项目根目录 `/Users/zhangjiawei/Documents/项目文档/WhatsLLM`） | 关键内容 / SHA-256 或规模 | 证据用途 |
|---|---|---|---|
| L01 | `AGENTS.md` | 项目工作区约定（3 行） | 确认本地隔离与只读保护边界 |
| L02 | `reproduction/PLAN.md` | R01 完整复现计划与 2026-12-07 03:00 CST 最新状态（71,987 bytes） | 接管 R01 状态、硬限制与历史记录边界 |
| L03 | `reproduction/runs/NTL-R01/README.md` | N01–N10 汇总状态（2026-12-07 03:01 CST） | 十对象复现进度与共享回退 SVC 发现 |
| L04 | `reproduction/runs/NTL-R01/07_CROSS_NOTEBOOK_MAP.md` | N01–N10 方法谱系、395.7 GB 分段解释与证据边界 | 谱系去重与阶段拆解 |
| L05 | `reproduction/runs/NTL-R01/DATA_TOUCH_AND_OOF_MATRIX.md` | N01–N10 数据接触、NTL666 train 泄漏、PB115/N10 bootstrap CI | 证据分级与泄漏边界 |
| L06 | `reproduction/runs/NTL-R01/EXTERNAL_EVALUATION_AUDIT.md` | 18 类 `rohan` 外部集与 `pool_v1` 重合审计（3,759/4,158 条） | 外部数据重合与独立验证集缺口 |
| L07 | `reproduction/runs/NTL-R01/VALIDATION_EVIDENCE_MAP.md` | 官方评分路径、统一验收标签、`dcw06` 外部增强退化记录 | 证据分级定义与 `NO_SCORE` 边界 |
| L08 | `reproduction/runs/NTL-R01/RUNTIME_PROFILE.md` | N02/N07/N08 200 行全路径实测耗时与 34s smoke 澄清 | 双 T4 阶段耗时与显存/磁盘区分 |
| L09 | `reproduction/runs/NTL-R01/local-validation/LOCAL_VALIDATION_ROUND2.md` | 本机第二轮独立验收摘要（N01–N10） | R01 交付验证状态 |
| L10 | `reproduction/runs/NTL-R01/N09/local/STATUS_REPORT_2026-12-07.md` | N09 2026-12-07 02:59 CST 停训状态、final norm 偏差、SVC OOF 0.43638 | N09 确切状态与已隔离无效运行记录 |
| L11 | `reproduction/runs/v1-local/REPORT.md` & `reproduction/runs/pb115/REPORT.md` | `v1-local` 5-fold BA 0.4694（GLM 召回 21.3%/16.0%）与 PB115 诊断 | 自主基线误差靶点与 GLM 似然信号证据 |
| L12 | `reproduction/runs/WhatsLLM_reports_2026-12-07.zip` | R01 交接压缩包（355,665 bytes，含 112 文件及 `INDEX.md`） | 核验交接压缩包存在且与本机目录一致 |
| L13 | `reproduction/data/official/train.csv` & `test.csv` | 官方 train（2,699 行 × 4 列，150 prompt）与公开 3 行 test | 只读描述统计（词长、标点、零换行） |
| L14 | `reproduction/data/dahal/pool_v1.parquet` | 34,940 行、14 源、2,252 prompt 组（仅 262 组满 18 类） | 只读描述统计与源分布审计 |
| L15 | `reproduction/data/n02-fast-smoke/ntl-18-model-corpus/ntl_18model_passages.parquet` | 20,503 行（严重偏 Claude 3.3k vs 300，词长窄 97–110） | 只读分布偏移审计 |
| L16 | `downloads/name-that-llm-recommended-resources/`（含 `DOWNLOAD_MANIFEST.md`） | 10 份原始 `.ipynb`、6 个浅克隆 GitHub 仓库（`pika919`、`rohanexploit`、`dcw06`、`jerrythomas`、`ssanjay0614`、`min414`）、本地 `alexchilton`/`autoresearch-arena` 快照 | 提取 N05/N06 失败表与噪声研究、`pika919` Section 6、`dcw06` 撤回记录、`rohan` 18 类 API 成本/reasoning 实测元数据 |
| L17 | `/Users/zhangjiawei/Documents/小插件/anti-codex/`（只读） | `README.md`、`core/rules/AGENTS.core.md`、`kaggle/rules/AGENTS.kaggle.md`、`core/scripts/{quota_snapshot,dispatch_codex}.py` | Anti-Codex 协作、额度守卫与 Astra 派发契约（未改动共享仓，`shared_repo_integrity: UNCHANGED`） |
| L18 | `reproduction/data/model-cache/qwen3-8b-base-trunk/source.json` | Qwen3-8B 本机缓存清单（24/36 层截断分类主干，无 untied `lm_head`） | 核验本机 8B 缓存不可直接用于 M5 完整语言似然 |
| L19 | `.anti-codex-state/tasks/ntl-r02-astra-review-v1.json` | GPT-6.2 Astra (`high`, `read-only`) 独立科研评审记录与 rollout 校验 | 独立科研评审凭证与必记保留项来源 |

---

## 2. 在线核查来源（2026-12-07 03:30–03:34 CST 访问）

| 编号 | URL / 标识 | 访问时间（CST） | 可读性 | 核查内容与边界注记 |
|---|---|---|---|---|
| W01 | Kaggle Name That LLM（overview / data / rules，经检索摘要与多源交叉核验）<br>`https://www.kaggle.com/competitions/name-that-llm/rules` | 2026-12-07 03:31 | 部分可读（检索索引交叉核验；未登录抓取私有/动态 DOM） | 核验截止日期：入赛/合队 `2027-01-06 23:59 UTC`，最终提交 `2027-01-13 23:59 UTC`；外部数据需免费公开可得；获奖开源条款与私有 API 数据边界标记为 R03 待确认项。 |
| W02 | `https://alexchilton.github.io/ml-competitions/board.html` | 2026-12-07 03:33 | **完整可读**（HTTP 200） | 第三方榜单抓取快照（页面标注 `scraped 2026-12-06 05:33 UTC`）：8,281 队，榜首 `NguyenThanhNhan` 0.82500，金线 0.77300（≤26），银线/最佳公开 Notebook 0.73000（≤414），铜线 0.72900（≤828）。仅作第三方态势参考。 |
| W03 | `https://autoresearch-arena.github.io/contests/name-that-llm/`（本地 2026-11-30 快照 + 联网交叉） | 2026-12-07 03:31 | 本地完整 + 联网摘要可读 | 本地 `snapshot.json`（`2026-11-30T23:01:00Z`）记录 0.726 追踪线与多项负对照实验。 |
| W04 | `https://github.com/stewari1210/name-that-llm` | 2026-12-07 03:31–03:32 | **完整可读**（GitHub API + raw `README.md`） | `license: None`、`pushed_at: 2026-10-18`；审阅其 120/30 主题分层切分、盲聚类 ARI 0.96、冻结 Qwen3-4B 统计（0.399）、E003 条件生成 LoRA 失败（0.230）与 E004 3 组漏斗（0.486）。 |
| W05 | `https://github.com/zayd8890/Name_That_LLM` | 2026-12-07 03:31–03:32 | 部分可读（GitHub API + raw `README.md` 可读；`SUBMISSIONS.md` 返回 404） | `license: None`、`pushed_at: 2026-10-26`；记录自研 8B 两阶段 QLoRA + n-gram 0.541 与多路由数据收集思路；无许可证不得复用代码。 |
| W06 | `https://arxiv.org/abs/2610.19583` & `https://komseok0109.github.io/ATLAS/` | 2026-12-07 03:31 | 摘要/项目页信息经检索可读 | Ko et al. (KAIST) **ATLAS** 论文与 MAABench：来源条件化语言建模 + token clipping（`argmax-prod`）用于家族级 OOD 模型归因。 |
| W07 | `https://doi.org/10.1145/3589335.3652501` | 2026-12-07 03:31 | 摘要/论文元数据经检索可读 | Hu et al. (*WWW '24 Companion*) **ContrastDistAA**：对比学习 + 互信息解耦内容与风格表征，提升跨主题作者归因鲁棒性。 |
| W08 | `https://arxiv.org/abs/2305.15004` | 2026-12-07 03:31 | 摘要/论文元数据经检索可读 | Wu et al. (*EMNLP 2023 Findings*) **LLMDet**：基于显著 n-gram 概率字典的离线代理困惑度与第三方多模型归因。 |
| W09 | 补充文献：Binoculars (Hans et al.)、Fast-DetectGPT (Bao et al.)、Ghostbuster (Verma et al.)、LUAR (Rivera-Soto et al.) | 2026-12-07 03:32 | 论文摘要经检索可读 | 支撑方向 B（双/多参考开源 LM 相对似然与跨模型比率）及方向 A（对比风格嵌入）。 |
| W10 | `https://openrouter.ai/api/v1/models`（公共只读目录，对应 `openrouter.ai/docs/api/api-reference/models/get-models`） | 2026-12-07 03:31–03:32 | **完整可读**（HTTP 200，464 模型 JSON） | 核查全部 18 个精确标签的目录 slug、输入/输出与 batch 标价、上下文长度。**未发付费请求，目录存在不等于实时调用可用。** |
| W11 | `https://openrouter.ai/terms` | 2026-12-07 03:33 | **完整可读**（HTTP 200，更新于 2026-08-31） | 核查条款：OpenRouter 要求用户遵守各上游 Model Provider 条款，自行判断 Outputs 使用是否合规。 |
| W12 | Hugging Face 公共元数据 API（`https://huggingface.co/api/models/...` 及 `LICENSE` 文本） | 2026-12-07 03:32–03:33 | **完整可读**（仅元数据与 LICENSE 文本，零权重下载） | 核查精确参数量与许可：`zai-org/GLM-5.3`（753.3B, custom GLM-5.3 License）、`zai-org/GLM-5.3-Flash`（321.3B, MIT）、`moonshotai/Kimi-K3`（2.78T, custom Kimi K3 License）、`Qwen/Qwen3-8B/14B/Embedding-8B/3.8-27B`（Apache-2.0）。 |
