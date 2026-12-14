# WhatsLLM · NTL-R12-R2｜D400 来源交集与缺口核验报告

- **状态标记**：`WAITING_A400` · `LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED`
- **新增费用 / API 调用**：`$0.00` / `0` 次请求（纯只读离线核验；未打开 `train.csv`、100-Holdout、Lockbox 或隐藏测试集）
- **配套机器可读交付**：`D400_R2_INTERSECTIONS.json`、`D400_R2_GAPS_BY_MODEL.csv`

---

## 1. 只读基线快照摘要与一一映射证明

### 1.1 固定只读快照 SHA-256

未发现比旧宽表更新的 D400 宽表快照；旧宽表 SHA-256 与 R1 基线完全一致。其中 `qwen3_8_max_results.csv` 本机行数自 R1 时的 1,072 增至 1,088，但宽表前 400 题均已满格且宽表字节未变。

| 文件（工作区相对路径） | 字节数 | SHA-256 | 基线核验 |
|---|---:|---|---|
| `data/anyrouter/reslut/first400_all_models_merged.csv` | 3,911,701 | `3d15b4f28667e7ad693cc2c6e63b5dfd42de9ba2755f065f49cb52a38fdf9c83` | `MATCH`（与 R1 一致） |
| `reproduction/data/n02-fast-smoke/ntl-18-model-corpus/ntl_18model_passages.parquet` | 7,844,470 | `e975ee3460463194f4baa7359b934614f83eeac88bbe5d04a70f94fd3e4d4286` | `MATCH` |
| `data/anyrouter/log/nonmissing_successes_archive.csv` | 1,286,432 | `0ef3367269259236fd594fbc3e41ba189e70887e19046e6a29b73fe84ae4e25e` | 固定快照 |
| `data/anyrouter/claude_heavy_supplement_table.csv` | 2,202,429 | `ccde6f46a2666836adcac054483a9776e6a6794136e7888db547f8fcee923778` | 固定快照 |
| `data/anyrouter/reslut/openrouter_anthropic_results.csv` | 27,624 | `4dd42358af8bf3076712a42d085c051287274326f39ea762f8f81c498dc2c7f4` | 固定快照 |
| `data/anyrouter/reslut/openrouter_google_results.csv` | 3,548,305 | `c3f6a45d3b040eb560bf2d528d1b55e8e6dd9c4d310ff5234382938e79228e3c` | 固定快照 |
| `data/anyrouter/reslut/openrouter_openai_results.csv` | 2,554,373 | `8f2eb9fa3aa3f532bfaa7cdc6535a2051de23d74bf26c770c8f08084d4503828` | 固定快照 |
| `data/anyrouter/reslut/glm_all_results.csv` | 6,085,769 | `e532bce80905c25cc1a311210c5549d1e93b04e2036e64cb61b6e9135d083486` | 固定快照 |
| `data/anyrouter/reslut/kimi_k3_results.csv` | 3,431,435 | `3881600728625795ee3fe3d3f46b048513121f810f7ff35159c17c6111fa8d44` | 固定快照 |
| `data/anyrouter/reslut/qwen3_8_max_results.csv` | 1,106,322 | `753e69a0f543b9057fa4ca286238879acc7b079f0cbb470b9fa915c3c5b153fa` | 固定快照 |
| `data/anyrouter/log/anthropic/errors.jsonl` | 13,938 | `795ad35bfbc2a92a826434f2e97e673412ff417b402319176e64512fea7ddc11` | 错误日志快照 |
| `data/anyrouter/log/openai/errors.jsonl` | 1,728 | `c766c806f916b3599d5c17bd0e579bcbb7cf46a92a1dd4105bc62cff23641178` | 错误日志快照 |
| `data/anyrouter/log/gemini/errors.jsonl` | 53,959 | `f10d1e3327904a0e4569f09346677ebdd34a8d42276c400d836f6d30d7266a82` | 错误日志快照 |
| `data/anyrouter/log/usage.csv` | 15,221 | `c17a597b807d95296b76ff7791991bace2f1c13197264068302abe2f496a0f94` | 用量日志快照 |
| `data/anyrouter/log/kimi/errors.jsonl` | 42,712 | `c279cf0f328ddec2c75d9c740f82797b2e005f20d54c4ac98d804d0853db3a8a` | Kimi 错误日志 |
| `data/anyrouter/log/kimi/usage_cny.csv` | 28,781 | `1cda0f173da165f40cc68370a5bedfa0a5f35b123f1d17253e36d6361993488e` | Kimi 用量日志 |
| `data/anyrouter/log/kimi/openrouter_requests.csv` | 698,810 | `6c31b6b25d634ec36124038d9bd1cb57dd496ebfb4a1539e10b46a3abf285734` | Kimi OR 请求日志 |
| `data/anyrouter/log/kimi/modal_fill_requests.csv` | 16,944 | `39b5161db0b5470db942c83378378ed8e409db287940037ee613de2f27b4213c` | Kimi Modal 日志 |

### 1.2 键唯一性、Source ID 一一映射与跨 Block 处理记录

- **400 题键唯一性与映射证明**：宽表共 `400` 行，唯一 `canonical_prompt_id = 400`、唯一 `source_prompt_id = 400`、唯一 `exact_prompt_sha256 = 400`；`canonical_prompt_id ↔ source_prompt_id ↔ exact_prompt_sha256` 均为严格 **1 对 1 双射**（最大度均为 `1`），`user_prompt` UTF-8 实算 SHA-256 与 `exact_prompt_sha256` 列错配数为 **`0`**。
- **非空格唯一性**：全部 `5,157` 个非空格的响应正文原字节 SHA-256 共有 **`5,157` 个唯一值**（`0` 组跨格重复响应正文）。
- **R03 隔离题核查**：`0` 题属于 R03 隔离集。
- **跨 Block 两题处理记录（脱敏聚合回执）**：A400 内共 `2` 题在原 18 模型语料库的 `other_13models` 块存在相同 `exact_prompt_sha256` 的对应条目（各含 `13` 个模型回答），现一律标注**隔离待裁决**（须核验是否与既有 P1/P2 或 B-Public 重合后再决定排除或去重）。单题标识与明文摘要仅保留于受控本地环境，脱敏聚合明细校验和为 `controlled_detail_sha256 = 9ab81539b6d9c9b89c4cb55be3d5427addee51c5a3c84098f3208d5399ea73a1`。

---

## 2. 彻底解开 R1 算术矛盾：Claude 集合精确交集（`U / W / M / O / A`）

设对齐键为 `(canonical_prompt_id, exact_prompt_sha256, exact_model)`：
- `U` = A400 全部 Claude 键，`400 × 5 = 2,000`；
- `W` = 宽表已填 Claude 键；`M` = 宽表缺格 Claude 键（`U = W ⊔ M`）；
- `O` = 原库 `ntl_18model_passages.parquet` 中有正文的键；
- `A` = 归档 `data/anyrouter/log/nonmissing_successes_archive.csv` 中有正文的键。

### 2.1 精确集合基数

| 集合 | 唯一键数 | 说明 |
|---|---:|---|
| `|U|` | **2,000** | `400` 题 × `5` 个 Claude 型号 |
| `|W|` | **7** | 全部为 `claude-opus-5` |
| `|M|` | **1,993** | 宽表全部缺失 Claude 格 |
| `|O|` | **1,993** | 原库正好缺 `claude-opus-5` 的那 7 题 |
| `|A|` | **1,199** | 归档 `1,199` 行全部落入 `U`（`0` 行越界，`0` 行 prompt SHA 错配） |
| **`|A ∩ W|`** | **0** | **7 个已填 `claude-opus-5` 格无一在归档 `A` 中！** |
| **`|A ∩ M|`** | **1,199** | **归档全部 `1,199` 键严格落在缺格 `M` 内！** |
| **`|O ∩ W|`** | **0** | **7 个已填 `claude-opus-5` 格无一在原库 `O` 中！** |
| **`|O ∩ M|`** | **1,993** | 原库全部 `1,993` 键严格覆盖缺格 `M`（`O = M`） |
| **`|O ∩ A|`** | **1,199** | `A ⊂ O = M`：其中原字节 SHA-256 完全相同 **`1`** 键，原字节不同 **`1,198`** 键 |

**矛盾成因裁决**：R1 JSON 第 374 行人工备注（`nonmissing_successes_archive_note`）误称“236 条 opus-5 中有 7 条已合入宽表、余 1,192 条未合入”，从而与同文件第 398–399 行实测的“缺格内 1 条相同、1,198 条不同”产生算术矛盾。R2 逐键原字节比对证实：**真实基数为 `|A ∩ W| = 0`、`｜A ∩ M｜ = 1,199`、`｜O ∩ W｜ = 0`、`｜O ∩ M｜ = 1,993`**；该 7 格 `claude-opus-5` **100% 来自 `data/anyrouter/reslut/openrouter_anthropic_results.csv`**，与原库 `O` 和归档 `A` 均不相交。因此缺格 `M` 内 `1` 条同文 + `1,198` 条异文 + `794` 条仅原库 = `1,993` 精确闭合，无任何算术矛盾。

### 2.2 按五个 Claude 版本输出 `W` 与 `M` 的六分类唯一键计数

#### 宽表已填集合 `W`（共 7 键）

| 模型 | 原库与归档同文 | 原库与归档异文 | 仅原库 | 仅归档 | 两边都无（实为 OpenRouter 独立补采） | 多文本未决 | 小计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `claude-fable-5` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `claude-opus-4-6` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `claude-opus-4-8` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `claude-opus-5` | 0 | 0 | 0 | 0 | **7** | 0 | **7** |
| `claude-sonnet-5` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| **合计** | **0** | **0** | **0** | **0** | **7** | **0** | **7** |

#### 宽表缺格集合 `M`（共 1,993 键）

| 模型 | 原库与归档同文 | 原库与归档异文 | 仅原库 | 仅归档 | 两边都无 | 多文本未决 | 小计 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `claude-fable-5` | 0 | 241 | 159 | 0 | 0 | 0 | 400 |
| `claude-opus-4-6` | 1 | 240 | 159 | 0 | 0 | 0 | 400 |
| `claude-opus-4-8` | 0 | 241 | 159 | 0 | 0 | 0 | 400 |
| `claude-opus-5` | 0 | 236 | 157 | 0 | 0 | 0 | 393 |
| `claude-sonnet-5` | 0 | 240 | 160 | 0 | 0 | 0 | 400 |
| **合计** | **1** | **1,198** | **794** | **0** | **0** | **0** | **1,993** |

---

## 3. 7 个已填 `claude-opus-5` 格三方聚合核验回执

已对宽表内全部 `7` 个已填 `claude-opus-5` 格逐一完成三方原字节比对，单题 ID 与单格正文 SHA-256 片段按脱敏规范仅留存受控本地环境，对外交付聚合校验回执如下：

| 聚合核验项 | 计数 / 结果 |
|---|---|
| 核验格数（`claude-opus-5`，宽表集合 `W`） | `7 / 7` |
| 位于原库 `O`（`ntl_18model_passages.parquet`） | `0 / 7` |
| 位于归档 `A`（`nonmissing_successes_archive.csv`） | `0 / 7` |
| 位于 `openrouter_anthropic_results.csv` | `7 / 7` |
| 宽表与 `openrouter_anthropic_results.csv` 正文原字节 SHA-256 精确一致 | `7 / 7` |
| 逐格上游路由 / `finish_reason` / 正式 R12 授权状态 | `UNKNOWN`（全部隔离待核） |
| 受控 7 格明细聚合校验和（`controlled_7cell_detail_sha256`） | `3c53a8689867fb11b4eb7c2ef89eb8393af0c900e98d17a051eb77d6a52e3057` |

因 `openrouter_anthropic_results.csv` 仅含 9 列（无单条路由承载方、`finish_reason` 与正式准入签名），其路由与授权状态现标为 **`UNKNOWN`（隔离待核）**；且归档 `A` 虽位于 `data/anyrouter/log/` 目录，但不据此推定单条来源，全部 `1,199` 条独立生成留档隔离、不靠分类分数或长度选优。

**原库 `O`（1,993 键）与归档 `A`（1,199 键）来源裁决**：
- 原库 `O` 虽满足 D400 原始 Claude 优先规则的唯一正文覆盖（1,993/1,993），但当前在 R05B-DATA01 中状态仍为 `PRESENT_UNVERIFIED`（缺少渠道/用途授权与上游版本元数据），故 **`admitted_for_r12 = 0`**，全部保留在隔离池。
- 归档 `A`（`nonmissing_successes_archive.csv`）1,199 键中 `1,198` 键与 `O` 正文原字节不同，作为独立生成另行留档隔离；`content_conflict_O_vs_A`（内容冲突）与 `admitted_for_r12 / isolated_or_auth_pending`（授权状态）在 `D400_R2_GAPS_BY_MODEL.csv` 中严格作为两个独立维度分别报告。

---

## 4. Gemini 48 格与 GPT 2 格错误日志精确核验（及 R1 字段定义说明）

### 4.1 R1 `error_jsonl_pairs_indexed = 0` 字段定义说明

在 R1 产物 `research/NTL-R12/R1/D400_RECONCILIATION_REPORT.json` 中：
- 第 366 行 `error_jsonl_pairs_indexed = 0` 为初版扫描脚本中未被赋值的遗留计数器字段；
- 同文件第 375 行 `openrouter_error_log_matches` 才是实际解析 `data/anyrouter/log/{anthropic,openai,gemini}/errors.jsonl` 后按模型统计的 A400 匹配唯一键数（`gemini-3.1-pro-preview: 22`、`gemini-3.6-flash: 22`、`gemini-3.7-flash: 3`、`gemini-3.8-flash: 2`、`gpt-5.6-sol: 1`、`gpt-5.6-terra: 1`）。
- 此外，R1 摘要将其泛称为 “HTTP 429 / IncompleteRead”，R2 按逐行 `error_code` 重新精确索引，发现 **48 个 Gemini 缺格中绝大多数（45/48）实为 `response_quality_rejected`，仅 1 条历史 `openrouter_http_429` 且该键后续已重试成功填回宽表！**

### 4.2 A400 范围内 Gemini & GPT 错误日志分项实测回执

| 模型 | 日志总事件(全表) | A400 内事件数 | A400 唯一错误键 | 重复尝试事件 | 后续已成功入宽表 | 仍缺格键 | 无错误日志缺格 | **真正缺失** (`response_quality_rejected`) | **结局未知** (`inflight`/`unknown`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gemini-3.1-pro-preview` | 41 | 22 | 22 | 0 | **1**（原 `openrouter_http_429`） | 21 | 0 | 20 | 1 (`interrupted_process_possible_inflight`) |
| `gemini-3.6-flash` | 48 | 23 | 22 | **1**（同键 2 次 quality_rejected） | 0 | 22 | 0 | 21 | 1 (`interrupted_process_possible_inflight`) |
| `gemini-3.7-flash` | 4 | 3 | 3 | 0 | 0 | 3 | 0 | 2 | 1 (`request_outcome_unknown`) |
| `gemini-3.8-flash` | 6 | 2 | 2 | 0 | 0 | 2 | 0 | 2 | 0 |
| `gpt-5.6-sol` | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 (`request_outcome_unknown` / `IncompleteRead`) |
| `gpt-5.6-terra` | 1 | 1 | 1 | 0 | 0 | 1 | 0 | 0 | 1 (`interrupted_process_possible_inflight`) |
| **合计（非 Claude 缺格）** | **101** | **52** | **51** | **1** | **1** | **50** | **0** | **45** | **5** |

> 说明：上述 5 条 `outcome_unknown`（3 条 Gemini + 2 条 GPT）严格维持“结局未知”标记，未自动重试、未补采、未产生新费用；`gpt-5.5` 全表有 1 条日志但不在 A400 内（A400 已满 400 格）。Anthropic 侧 `errors.jsonl` 在 A400 内另有 `claude-fable-5` 11 事件 / 10 键（全 `404`，1 次重复尝试）和 `claude-opus-5` 10 事件 / 10 键（9 次 `404` + 1 次 `interrupted_process_possible_inflight`），详见 `D400_R2_INTERSECTIONS.json`。

---

## 5. 5,157 个非空格来源、元数据与题面排除核验

### 5.1 100% 原字节溯源结果（`0` 未匹配）

| 来源文件 | 覆盖模型 | 宽表非空格数 | 原字节匹配数 | 未匹配数 |
|---|---|---:|---:|---:|
| `openrouter_anthropic_results.csv` | `claude-opus-5` | 7 | 7 | 0 |
| `openrouter_google_results.csv` | Gemini 4 型号 | 1,552 | 1,552 | 0 |
| `openrouter_openai_results.csv` | GPT 5 型号 | 1,998 | 1,998 | 0 |
| `glm_all_results.csv` | `glm-5.3`, `glm-5.3-flash` | 800 | 800 | 0 |
| `kimi_k3_results.csv` | `kimi-k3` | 400 | 400 | 0 |
| `qwen3_8_max_results.csv` | `qwen3.8-max` | 400 | 400 | 0 |
| **合计** | **14 型号非空** | **5,157** | **5,157** | **0** |

### 5.2 逐格真实路由、版本、截断、授权与题面重合核验（不可用短文/模板筛查替代）

| 核验维度 | 当前状态 | 实测依据 |
|---|---|---|
| 逐格真实上游路由 (`route_provider`) | **`UNKNOWN`** | 6 张结果 CSV 均为 9 列结构，未记录 `route_provider` / `request_id`；`kimi/openrouter_requests.csv` 与 `modal_fill_requests.csv` 在 A400 内均为 `0` 行（A400 前 400 题来自早期原生批，仅有聚合 `usage_cny.csv`）。 |
| 逐格真实上游模型版本字符串 | **`UNKNOWN`** | 6 张结果 CSV 仅存短名 `model_id`，无上游返回的精确模型版本快照字段。 |
| 逐格截断证明 (`finish_reason` / token 计费回执) | **`UNKNOWN`** | 6 张结果 CSV 无 `finish_reason` 或 `completion_tokens`；`qwen_batch_run_20261213/` 本地仅存 `inputs/` 与 `manifest.json`，无原始 `outputs/` JSONL。 |
| 跨格重复正文检查 | **PASS（0 重复）** | 5,157 格拥有 5,157 个唯一原字节 SHA-256。 |
| R12 正式数据渠道 / ToS 准入签批 | **`UNKNOWN`（未通过）** | 尚未取得 Controller / D400 对 A400 外部语料正式准入签批（含原生/OpenRouter/Batch 渠道条款与原库 `O` 来源证明）。 |
| 题面排除证明（对官方 `train.csv` / Dev50 / Holdout / Lockbox / P1-P2） | **`UNKNOWN`** | `r06_dev50_projection.parquet` 仅含 `['id', 'prompt_id', 'text', 'model', 'r06_dev_fold']`（回答正文，无原题面文本）；严格遵守禁令未打开 `train.csv`、Holdout、Lockbox 及隐藏测试集；且发现 2 题存在 `other_13models` 跨 block 重复待裁决。 |

### 5.3 所缺凭证最小清单（A400 准入前必需）

1. **受控题面指纹排除证明**：由受控环境出具 `A400` 400 条 `exact_prompt_sha256` 与官方 `train.csv`、100-Holdout、Lockbox、隐藏测试集及已用 P1/P2（含跨 block 2 题）的零重合受控哈希证明。
2. **Claude 原库 `O`（1,993 键）正式来源与准入证明**：确认 `ntl_18model_passages.parquet` 中 `claude_5models` 块的采集渠道、精确模型版本与 R12 用途授权（以及是否排除/如何处理 7 格 OpenRouter 补采的 `claude-opus-5` 与 1,199 键 `nonmissing_successes_archive.csv` 隔离档）。
3. **非 Claude 5,150 格逐格采集元数据回执**：每格对应上游 `route_provider`、精确返回模型版本、`finish_reason`（非 `length` 截断证明）及官方/OpenRouter 账单/批次归档证明。
4. **50 个缺格处置裁决**：对 45 个 `response_quality_rejected` 缺格与 5 个 `outcome_unknown`（含 `IncompleteRead` 与 `interrupted_process_possible_inflight`）缺格，先在受控采集环境核查上游成功回执/账单，再由 Controller 决定补采或裁定缺格处理方式。

---

## 6. D400 最终结论

- **400 题中满足 18 模型完整且已准入题数**：**`0 / 400`**
- **数据就绪状态**：**`WAITING_A400`**（不可进入真实 R12 训练或生产计分）
- **生产权限**：**`NOT_AUTHORIZED`**
