# NTL-D400-S3｜独立公共数据对照准备方案（`P137_INDEPENDENT_PREP.md`）

- **状态标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NOT_LAUNCHED_IN_S3` · `NEW_PAID_SPEND_USD=0`
- **互斥提交原则**：外部数据 20 拟合对照在 `D0 + D200`（仅当 A400 完整题准入 `≥ 200` 且满足整簇、预算与锁定条件时优先）与 `D0 + P100`（当 A400 仍 `< 200` 且 `P137` 完成独立准入后）之间**二选一、最多提交一个**；**本轮不启动任何一组 20 拟合，且绝不依据 Route 2（`G/B/U/L`）的分数更改外部数据比较方案**。

---

## 1. 当前唯一推荐提交的外部数据候选：`P137`（`D0 + P100`）

鉴于 A400 今日完整题可证准入数为 **`0 / 400`**（且 OpenRouter 本地无逐行 `generation_id`），在 A400 未达 `≥ 200` 完整题前，保留 `P137` 作为独立外部数据对照准备（**严禁填入 A400、严禁改名为 `D100`、跨 R03/R05B 严格只计一次**）。

### 1.1 独立核实清单（数据、来源、题面排除、许可、词长与筛选依赖）

| 核实维度 | 实测证据与透明披露 |
|---|---|
| **本地文件与去重** | `data/curated/NTL-R05B-DATA01/passages_clean_new_candidate.parquet`（SHA-256 `e03e9d9ecc90f96abdbaa61d2511bc4fcb7d5168886153db815d5b8258ccc12b`）；**137 组完整 18 版 = 2,466 行**，全量唯一计次，绝不跨 R03/R05B 重复计算 |
| **上游来源与服务真实性** | Live Kaggle 核验 `prvsiyan/prvsiyans-extended-name-that-llm-dataset`（Data Explorer v14 / Card v15）；`2026-10-17` 单次统一采集；**137/137 `gemini-3.7-flash` 经 Google Vertex AI Express 一手直连**（`requested == served`、`STOP`）；`2,466/2,466` 精确型号匹配、`0` `kaggle_proxy` |
| **题面与数据排除** | 与 R03 冻结验证集零重叠（`0` 漏网）、与 A400 原文零重叠（`0` 重复）；严禁与 `train.csv`、100-Holdout、Lockbox 混合 |
| **许可核查与待签项** | Dataset Card 对 `split == "new"` 标注 **`CC BY 4.0`**，但同时如实披露两项合规待签点：① v4 变更日志曾提 `CC BY-SA 4.0`；② 仓库内无独立 `LICENSE` 文件。**须由 Controller 书面签核本地研究许可后方可启用** |
| **上游词长与筛选依赖（透明披露）** | 上游按 `prompt × model` 从官方 `train.csv` 词数直方图 `[40, 250]` 独立抽样 `target_words`（每题含 `14–18` 个不同目标词数，18 类均值跨度 `106.52–123.55` 词），并经 `passes_funnel`（与竞赛语料 `<3` 共享 8-gram，实测最大 `0`）筛选。因此存在残余词长线索与竞赛依赖筛选，**实验结果仅可解释为该公共配方下的本地研究对照，不可替代 A400，也不可据此申请新采集采购** |

---

## 2. 预锁注册表与最小审批要素（不启动训练）

- **独立预锁注册表**：[P137_PUBLIC_CONTRAST_REGISTRY.json](../S2/P137_PUBLIC_CONTRAST_REGISTRY.json)
  - 科学配置摘要：`p137_scientific_config_sha256 = 424942db735fd7d2f694f1eb25af67277da494bdebac8fd1ecec7a7b7dc2de5d`
  - 全部 8 项运行时绑定均为 `null`，严格隔离于 `S1_REGISTRY.json` 与 `ROUTE2_GBUL_REGISTRY.json`。
- **对比设计与估算预算**：
  - 唯一主对比：**`D0 + P100`**（100 组 / 1,800 独有外部行，4× 轮换保持与 S1 相同的 7,920 位置/轮与 2:1 固定/替换损失权重；**20 次拟合，规划估算 `≈ 4.95` L40 GPU-h**；`P50` 默认关闭，不单跑 `D0`）。
  - 独立后端入口：`s1_cli.py --mode train-p137` 与 `--mode score-p137`（已在隔离副本通过命名空间隔离与 fail-closed 验证；训练与计分授权严格分离）。
- **审批触发条件**：
  - **路径 A（若在批复前 A400 解阻至 `N ≥ 200` 完整题）**：撤回 `D0 + P100` 申请，改为优先提交 **S1 `D0 + D200`**（`≈ 4.95` L40 GPU-h）；
  - **路径 B（若 A400 仍 `< 200`）**：在完成 Route 2（`< 0.25` GPU-h）后，由 Controller 针对 `P137` 本地研究许可 + 6 项训练运行绑定 + 2 项独立计分绑定分步批复 **`D0 + P100`**。
