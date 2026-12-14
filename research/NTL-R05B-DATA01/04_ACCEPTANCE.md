# NTL-R05B-DATA01 — 验收审计、安全边界与下一步决策清单（`04_ACCEPTANCE.md`）

> **验收日期**：2026-12-08（北京时间）  
> **独立 Sol 终审结论**：**`PASS`**（`ntl-r05b-data01-sol-review-v4`，0 blockers，全部 v1–v3 发现项已闭环验证）  
> **顶层状态**：**`R05B_DATA01_PARTIAL_READY_FOR_CONTROLLER_REVIEW`**（轨道 A = `ADMISSION_PENDING`；轨道 B = `PROMPT_INVENTORY_READY`）

---

## 1. 硬门禁与安全边界验收总表

| 验收项 | 硬要求 | 实测证据 | 结论 |
|---|---|---|---|
| **全量单元测试与失败注入** | 全量发现测试 `0` 失败、`0` 错误，覆盖失败注入 | **`96 / 96` PASS**（历史 R03–R05A `70` 项 + 轨道 A `18` 项含裸 DataFrame 绕过/矛盾审批/`verified=false`/`Unverified` 变体/重复 JSON key/TOCTOU 快照替换 + 轨道 B `8` 项含无 `train.csv` 打开/单条 `PARTIAL` 拒入计划/跨 block 隔离/双次确定性） | **PASS** |
| **独立 Sol 只读审计闭环** | 新线程只读独立审查，发现项由 Luna Max 修复并复核清零 | `GPT-6.2 Sol` 4 轮闭环（`v1`→`v4` 终审 **`PASS`**，0 blockers） | **PASS** |
| **Lockbox 与数据访问边界** | 不读 Lockbox 明文/标签、零打开记录、轨道 B 零 `train.csv` 依赖 | `data/processed/lockbox_access_log.jsonl` 与解封哨兵均不存在，累计打开 `0` 次；注：轨道 B v1 曾误调 R03 `isolated_official_overlap_gate`（内部解析 `train.csv` 仅返布尔值、不暴露明文且未记 Lockbox 打开），被 Sol v1 标为 CRITICAL 后，Luna Max 已在修复版中**彻底移除所有 `train.csv` / `lockbox` 引用**，改用纯冻结 R03 `quarantine_index.json` 并加无 `train.csv` 打开回归单测 | **PASS** |
| **R03 历史不可变性与准入门禁** | 不覆盖 R03 `admit=0`，未获批准绝不拟合真实 D1 | R03 `public_data_admission_manifest.json` SHA-256 `8e8b23d61d028c934cadc633cad96bca7e59e3bce9e8eceed4e823eca5d64617` 零改动（`admit=0`）；轨道 A `admission_status = ADMISSION_PENDING`，真实外部 D1 拟合行数 = **`0`** | **PASS** |
| **零花费 / 零 API / 零远端 / 零提交** | 零 AnyRouter/API 调用、零密钥、零远端操作、零提交 | 花费 **`$0.00`**，API/AnyRouter 请求 **`0`** 次，新生成回答 **`0`** 条，远端 L40 操作 **`0`** 次，Kaggle 提交 **`0`** 次，文件删除 **`0`** 次 | **PASS** |
| **受保护资产与共享仓完整** | R01–R05A 资产零改动，共享 `anti-codex` 干净 | 全部冻结 SHA-256 精确一致，共享 `anti-codex` `git status` 干净 | **PASS** |
| **报告包零原文/零密钥泄漏** | 报告 ZIP 不含官方文本、原始 Prompt 全文、模型回答全文、密钥或远端秘密 | 自动化解包扫描（对照 2,699 条官方文本 + 3,638 条 `ntl_18model_corpus` Prompt + 4,158 条 `passages_clean:new` 回答 + 密钥/IP 正则）：**`0` 命中** | **PASS** |

---

## 2. Codex 实现（Luna Max）与独立 Sol 只读审计全链路记录

> 严格按规则分开记录 `output_tokens` 与 `reasoning_output_tokens`，**不相加**。轨道 B 全部 3,638 条 Prompt 均由 `GPT-6 Luna Max` 编写确定性 Python 脚本处理，未降档、未让模型逐条阅读或改写。

| Task ID | 模型 / 档位 / 沙箱 | Thread ID | 耗时 | Input / Cached | Output Tokens | Reasoning Tokens | 结论与要点 |
|---|---|---|---:|---:|---:|---:|---|
| `ntl-r05b-data01-luna-track-a` | `gpt-6-luna` / `max` / `workspace-write` | `01a255e7-7a74-75a0-875c-c69885f528e8` | 7,041s | 5,643,863 / 5,478,272 | 83,169 | 45,428 | OK：轨道 A 清洗治理（137 完整组/2,466 行，R2∩R3=87）+ A3 fail-closed 接口 + 9 单测 |
| `ntl-r05b-data01-luna-track-b` | `gpt-6-luna` / `max` / `workspace-write` | `01a255e7-7c83-7940-a54c-f85a91510de3` | 7,788s | 7,556,285 / 7,178,240 | 95,328 | 49,383 | OK：轨道 B 3,638/3,638 逐字节恢复 + 43 跨 block 重合新发现 + 10 项交付物 + 6 单测 |
| `ntl-r05b-data01-sol-review-v1` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a2565f-0b48-7832-afdb-40d56c07c37a` | 469s | 2,792,529 / 2,692,480 | 16,148 | 1,186 | **FAIL（初审）**：独立复算全部交集与守恒通过；抓出 1 CRITICAL（轨道 B 调用 `isolated_official_overlap_gate`）、1 HIGH（轨道 A `fit_paired_cv` 裸框绕过）、1 MEDIUM（单条 `PARTIAL` 可入计划） |
| `ntl-r05b-data01-luna-track-a-fix` | `gpt-6-luna` / `max` / `workspace-write` | `01a255e7-7a74-75a0-875c-c69885f528e8` | 548s | 11,324,667 / 11,098,624 | 108,113 | 59,308 | OK：封堵裸 DataFrame 绕过、修正 `data/reconstructed_prompts/train_prompts_reconstructed.csv` 路径（150 行、0 重合），13/13 单测过 |
| `ntl-r05b-data01-luna-track-b-fix` | `gpt-6-luna` / `max` / `workspace-write` | `01a255e7-7c83-7940-a54c-f85a91510de3` | 726s | 15,008,928 / 14,532,736 | 125,806 | 65,580 | OK：彻底清除 `train.csv`/`lockbox` 调用（纯冻结 R03 哈希），强制 `RECOVERED_VERBATIM` 入计划，重生成 10 项确定性交付物，8/8 单测过 |
| `ntl-r05b-data01-sol-review-v2` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a2565f-0b48-7832-afdb-40d56c07c37a` | 227s | 4,546,025 / 4,418,176 | 22,710 | 1,428 | **FAIL（复审）**：轨道 B 全部 PASS；指出 `track_a_train.py` 清单白名单与 TOCTOU 二次打开文件两项加固点 |
| `ntl-r05b-data01-luna-track-a-fix2` | `gpt-6-luna` / `max` / `workspace-write` | `01a255e7-7a74-75a0-875c-c69885f528e8` | 418s | 12,169,997 / 11,883,648 | 124,131 | 69,952 | OK：加固白名单与单次 `read_bytes()` + `BytesIO` 解码防 TOCTOU，94/94 全量单测过 |
| `ntl-r05b-data01-sol-review-v3` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a2565f-0b48-7832-afdb-40d56c07c37a` | 115s | 5,674,436 / 5,537,152 | 25,527 | 1,603 | **FAIL（三审）**：单次快照防 TOCTOU 通过；指出 `Unverified` 大小写/空白变体与 JSON 重复 key 两处解析边界 |
| `ntl-r05b-data01-luna-track-a-fix3` | `gpt-6-luna` / `max` / `workspace-write` | `01a255e7-7a74-75a0-875c-c69885f528e8` | 234s | 13,006,247 / 12,690,432 | 132,952 | 75,268 | OK：拒绝非规范/非空 `unverified` 变体 + `object_pairs_hook` 拒重复/碰撞 JSON key，**96/96 全量单测过** |
| `ntl-r05b-data01-sol-review-v4` | **`gpt-6.2-sol`** / `medium` / **`read-only`** | `01a2565f-0b48-7832-afdb-40d56c07c37a` | 85s | 6,875,457 / 6,730,112 | 28,048 | 1,629 | **`PASS`（终审）**：132 项无效 `unverified` 探针 + 15 项重复/碰撞 key 探针全部精准拦截，**0 blockers** |

---

## 3. 受保护冻结资产 SHA-256 核验

以下受保护资产经自动化验收脚本（`artifacts/acceptance_check.json`）逐一核对，全程零篡改：
- 官方 `reproduction/data/official/train.csv`：`40a22ce8d88c5f46feb4637a099db815bef5f713ffe53e89dbe1b7b21de77707`
- R03 `canonical_split_sha256`：`03b280a645ba898968c3744d56eaa3e239c563cff3ca0cf5d976728cf135cd35`
- R03 `public_data_admission_manifest.json`：`8e8b23d61d028c934cadc633cad96bca7e59e3bce9e8eceed4e823eca5d64617`（`admit = 0`）
- R02 ZIP：`54ea70de8840cebf149b5a6a73a2b66871f6f27c487838b2da937ca2c6e6552b`
- R03 ZIP：`f1250a1bca99cf207c28fcb3ed801f3c6d040cda427ddabbae41981d0f9f8301`
- R04 ZIP：`583209de46044fd816679c0a0777f438197084433c18abde9dc67b12691741d4`
- R04 `protocol_config.json`：`1f0dd38238a34f75fbaed582d95e5a3ec3408665971eaecd05e29bfdf4cea63d`
- R05A ZIP：`772d2586da6648c5cf3f6ff75ed94fd7f430d5580cb606a710aa1831f862795a`
- R05A `protocol_config.json`：`4215ef2fcdaffdf8c695fb71515967d1f3ede9568065c7d8b61a044dd39a4f7c`
- 轨道 A 原始源 `passages_clean.csv`：`502653b8cc053bc1ef08920d0ddda892e8b656f14229e38e0755d8a2f079eaf9`
- 轨道 B 原始源 `ntl_18model_passages.parquet`：`e975ee3460463194f4baa7359b934614f83eeac88bbe5d04a70f94fd3e4d4286`

---

## 4. 下一轮需要用户与 Controller 决定的实质问题

1. **轨道 A（`passages_clean:new` 137 组 / 2,466 行）是否放行 A3**：请人工/登录核验并签核（a）Kaggle Rules §2.6 与 Discussion #752084 原文（含 `gemini-3.7-flash` 10 月 8 日路由争议）；（b）`prvsiyan` Kaggle 数据集页许可证、`provenance_summary.json` 及本机文件 SHA-256 一致性；（c）六家上游提供方条款风险接受度。如批复准入，只需更新 `admission_manifest.json` 即可立跑 D0 vs D1（B03 CPU 优先，可选 L40 ModernBERT-base 纯 CE）。
2. **轨道 B（3,489 条去重待补 Prompt 库）下一步补采路线**：请结合用户对 AnyRouter.top 条款/真实路由/隐含 system prompt 的独立研究结论，或决定是否改用已核清条款的官方 API / OpenRouter 按小规模平衡组（如 50 / 100 组）做受控试点，并明确跨 block 42 组重合对（546 个已有对应 block 单元）的去重策略。
3. **纯官方多骨干算力轨道（零外部数据依赖，可随时独立启动）**：若公开数据准入仍需等待，可优先批准仅在纯官方 5 折 Dev 上利用 8×L40 已预置的开源底座推进 `deberta-v3-large`、`ModernBERT-large` 与 `M5a` 开源小 LM 困惑度特征（`Qwen3-1.7B-Base` / `SmolLM2-1.7B`）。
