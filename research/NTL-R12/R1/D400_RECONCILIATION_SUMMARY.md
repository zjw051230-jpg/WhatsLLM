# NTL-R12-R1 D400 同步对账摘要（`D400_RECONCILIATION_SUMMARY.md`）

- **Experiment**: `NTL-R12-R1` · `WAITING_A400`
- **Scope & Clearance**: `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · 新增 API 请求 `0` · 费用 `$0.00`

---

## 1. 快照哈希与总体覆盖

- **宽表快照**：`data/anyrouter/reslut/first400_all_models_merged.csv`
- **当前 SHA-256**：`3d15b4f28667e7ad693cc2c6e63b5dfd42de9ba2755f065f49cb52a38fdf9c83`（与原追溯哈希**完全一致**，尚无更新版 D400 快照）
- **覆盖统计**：`400` 唯一题 × `18` 规范模型 = `7,200` 格；完整 18 版本题组 **`0 / 400`**；非空格 **`5,157`**（质检 `0` 条短文本 `<30` 字符、`0` 条报错模板、`0` 条同模型内重复）；缺格 **`2,043`**（Claude `1,993`、Gemini `48`、GPT `2`、其余 `0`）。

---

## 2. 全部 `2,043` 缺格的精确互斥分类分解（逐模型加总精确守恒）

匹配规则：严格采用 `source_prompt_id -> canonical_prompt_id` 一对一主键 + `exact_prompt_sha256` + 精确规范模型名（禁止模糊内容匹配）。

| 模型版本 | 总缺口 | 直接可恢复 | 待修正映射 | 重复或冲突 (`duplicate_or_conflict`) | 渠道/授权未核清 (`channel_or_auth_unverified`) | 截断或失败 (`truncated_or_failed`) | 确无记录 | 无法核实 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `claude-fable-5` | `400` | `0` | `0` | `241` | `159` | `0` | `0` | `0` |
| `claude-opus-4-6` | `400` | `0` | `0` | `240` | `160` | `0` | `0` | `0` |
| `claude-opus-4-8` | `400` | `0` | `0` | `241` | `159` | `0` | `0` | `0` |
| `claude-opus-5` | `393` | `0` | `0` | `236` | `157` | `0` | `0` | `0` |
| `claude-sonnet-5` | `400` | `0` | `0` | `240` | `160` | `0` | `0` | `0` |
| `gemini-3.1-pro-preview` | `21` | `0` | `0` | `0` | `0` | `21` | `0` | `0` |
| `gemini-3.6-flash` | `22` | `0` | `0` | `0` | `0` | `22` | `0` | `0` |
| `gemini-3.7-flash` | `3` | `0` | `0` | `0` | `0` | `3` | `0` | `0` |
| `gemini-3.8-flash` | `2` | `0` | `0` | `0` | `0` | `2` | `0` | `0` |
| `gpt-5.6-sol` | `1` | `0` | `0` | `0` | `0` | `1` | `0` | `0` |
| `gpt-5.6-terra` | `1` | `0` | `0` | `0` | `0` | `1` | `0` | `0` |
| **合计** | **`2,043`** | **`0`** | **`0`** | **`1,198`** | **`795`** | **`50`** | **`0`** | **`0`** |

### 核心溯源与风险发现
1. **Claude 1,993 格全部在原始库有精确匹配，但检出 1,198 格双源文本冲突**：
   - `reproduction/data/n02-fast-smoke/ntl-18-model-corpus/ntl_18model_passages.parquet`（SHA-256 `e975ee3460463194f4baa7359b934614f83eeac88bbe5d04a70f94fd3e4d4286`）中精确命中全部 **`1,993 / 1,993`** 格（`0` 题命中 R03 隔离清单 `quarantine_prompt_index.csv`；`2` 题存在跨 block 重复记录）。
   - 然而 `data/anyrouter/log/nonmissing_successes_archive.csv`（`1,199` 条 Claude 记录）与原始库逐文本 SHA-256 核对发现：**仅 `1` 条文本相同，`1,198` 条文本不同**（系 AnyRouter 对这 241 题另行生成的冲突版本，严禁混用）。故 `1,198` 格严格归入 `duplicate_or_conflict`；其余 `795` 格归入 `channel_or_auth_unverified`（按 R05B-DATA01 登记，原始库 Claude 回答为 `PRESENT_UNVERIFIED`，须由 D400 单独核清渠道与授权，R12 不替其裁决或合并）。
2. **Gemini 48 格 + GPT 2 格 = 50 格全部有明确报错日志**：
   - 全部 `48` 格 Gemini 在 `data/anyrouter/log/gemini/errors.jsonl` 有 `openrouter_http_429` 记录；`2` 格 GPT（`gpt-5.6-sol`、`gpt-5.6-terra`）在 `data/anyrouter/log/openai/errors.jsonl` 有 `IncompleteRead / request_outcome_unknown` 记录（另 `anthropic/errors.jsonl` 记录 `claude-opus-4-6` 与 `claude-opus-4-8` 不在 OpenRouter 目录中）。
3. **跨边界题面重合证明缺口（§3）**：
   - `r06_dev50_projection.parquet` 仅含列 `['id', 'prompt_id', 'text', 'model', 'r06_dev_fold']`，不含原始 `prompt` 文本。现有只拿 A400 题面与 Dev50 回答正文比对的做法无法证明题面间无重合；本单严格**未打开** `train.csv`、Holdout、Lockbox 或隐藏测试来补证，须由 D400 提供受控题面哈希隔离证明。
