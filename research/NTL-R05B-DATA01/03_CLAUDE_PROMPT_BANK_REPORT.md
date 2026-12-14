# NTL-R05B-DATA01 — Claude-heavy NTL 18 Model Corpus 原始提示词库整理报告（`03_CLAUDE_PROMPT_BANK_REPORT.md`）

> **日期**：2026-12-08（北京时间）  
> **轨道 B 状态**：**`PROMPT_INVENTORY_READY`**  
> **执行主体**：全部提取、对齐、去重、隔离核验与 10 项资产生成均由 **`GPT-6 Luna Max (effort=max)`** 编写并运行纯确定性 Python 脚本完成（[`src/whatsllm/experiments/r05b_data01/track_b_prompt_bank.py`](file:///Users/zhangjiawei/Documents/项目文档/WhatsLLM/src/whatsllm/experiments/r05b_data01/track_b_prompt_bank.py)），零人工/LLM 逐条改写、零 API 调用、零 AnyRouter 请求、零回答入训。  
> **隐私与打包边界**：全部包含原始 Prompt 正文的 JSONL 文件仅保存在本机受控私有目录 `research/NTL-R05B-DATA01/prompt_bank/`，**绝不随本轮报告 ZIP 打包外发**。

---

## 1. 权威来源核实与结构发现（B0 & B1）

- **来源目录**：`reproduction/data/n02-fast-smoke/ntl-18-model-corpus/`
- **权威源文件校验**：
  - `ntl_18model_passages.parquet`（`20,503` 行，SHA-256 `e975ee3460463194f4baa7359b934614f83eeac88bbe5d04a70f94fd3e4d4286`，与 R03 冻结哈希完全一致）
  - `prompts.csv`（`3,638` 行，列 `['block', 'prompt_id', 'domain', 'topic', 'prompt']`，SHA-256 `2c830d9c0b0455504590a9a5978d85cd6339b63bdb2591c97349c0a77fabef14`）
  - `README.md` 与 `stats.json`（声明作者原创 Prompt 与数据集采用 **CC BY 4.0**，并明确提示 *"Respect the providers' terms of use"*；`claude_5models` 于 2026-11-02 经 Anthropic Messages API 生成，`other_13models` 于 2026-11-02 经 OpenRouter 生成）。
- **逐字节保真核验**：
  - `prompts.csv` 与 `ntl_18model_passages.parquet` 的 `prompt_id` 集合 **100% 一一对应**（`0` 个仅存于 CSV 或仅存于 Parquet 的 ID，`0` 个 block 不匹配）；
  - 全部 **`20,503 / 20,503`** 条回答中的 `prompt` 列与 `prompts.csv` 原文 **UTF-8 逐字节完全一致**（`0` 个空白差异、`0` 个截断或改写）；
  - 源数据中不含 `system_prompt` 或多轮 `messages` 字段（均如实标记为 `null` / 不存在，无任何角色捏造）；正则结构扫描确认全部 `3,638` 条原始 Prompt 均内含明确的 100 词目标要求，`0` 个未展开模板占位符、`0` 个角色序列化标记。

---

## 2. 完整数量守恒、跨 Block 重合新发现与隔离账本（B2 & B3）

### 2.1 恢复与处置守恒表

| 统计项 | 精确计数 | 校验说明 |
|---|---:|---|
| 源 Prompt 总数（`prompts.csv` / `passages.parquet`） | **`3,638`** | `claude_5models`: `3,338`；`other_13models`: `300` |
| 逐字节原样恢复（`RECOVERED_VERBATIM`） | **`3,638`** | `PARTIAL = 0`，`MISSING_ORIGINAL_PROMPT = 0`（`3,638 + 0 + 0 = 3,638` 守恒） |
| 唯一精确 UTF-8 哈希数 / 唯一规范化哈希数 | **`3,595` / `3,595`** | 精确哈希与规范化哈希去重结果完全一致 |
| **跨 Block 精确/规范化重合组数（新发现）** | **`43` 组** | **纠偏原 README 宣称**：尽管原 README 称两个 block 使用不同题集，逐字节哈希核验实际发现 **`43` 组完全相同的 Prompt 同时出现在 `claude_5models` 与 `other_13models` 下（不同 `prompt_id`）**；block 内重复为 **`0` 组**，同 ID 不同 Prompt 冲突为 **`0` 组** |
| **R03 冻结隔离 Prompt 数（`quarantined`）** | **`107`** | 仅消费 R03 冻结 `.anti-codex-state/r03_local_artifacts/quarantine_index.json` 与 `public_data_admission_manifest.json`（**零 `train.csv` / Lockbox 读取**），对应 **`599`** 条隔离回答（R03 冻结总计 `266` 直接官方命中 + `333` 关联传播；43 组跨 block 重合中有 1 组两侧 ID 均被 R03 独立隔离，两侧原文均已扣留并排除出待采计划） |
| 重复次级 Prompt 数（`duplicate_secondary`） | **`42`** | 其余 42 组洁净跨 block 精确重复对保留主代表、将次级 ID 记入 `duplicate_prompt_groups.csv` |
| **去重待补候选 Prompt 数（`future_collection_plan.jsonl`）** | **`3,489`** | 严格满足 `3,489 + 42 + 107 + 0 (unrecoverable) = 3,638` 守恒 |

### 2.2 18 类规范标签覆盖矩阵与缺失单元统计

在全部 `3,638 × 18 = 65,484` 个 `(prompt, canonical_model)` 单元中：
- **已有回答单元总数**：**`20,503`**（与 `ntl_18model_passages.parquet` 总行数严格相等），其中：
  - `PRESENT_UNVERIFIED`（存在且未命中 R03 隔离，但因上游条款与 block 倾斜**未准入训练**）：**`19,904`**；
  - `PRESENT_QUARANTINED`（命中 R03 官方重合/关联隔离）：**`599`**；
- **缺失未生成单元总数（`MISSING_NOT_GENERATED`）**：**`44,981`**（全部隶属 18 个规范标签）；
- **去重待补计划（`future_collection_plan.jsonl`，`3,489` 条候选）**：
  - 待补目标模型单元总数：**`43,444`**（注：Sol 审阅核实这 `42` 组洁净跨 block 重复对按代表 block 记录缺失模型，未自动跨 block 合并，因此其中有 `546` 个目标模型单元在对应另一 block 中已有生成记录，后续若抽样补采需按需选择是否跨 block 联合去重）；
  - 全部条目强制标注 `collection_status = "PENDING_PROVIDER_AND_USER_AUTHORIZATION"` 与 `target_channel = "PENDING_AUTHORIZED_PROVIDER"`，不含任何 API Key 或可直接调用的端点；
  - **禁止一次性补齐全部 3,338 条 Claude 题目**：清单仅提供完整库存与小规模平衡试点规模参考（如后续按 50 / 100 / 200 组抽样验证，不做未经核实的平台价格承诺）。

---

## 3. 本机私有 Prompt Bank 交付物绝对路径与 SHA-256 清单

> **目录绝对路径**：`/Users/zhangjiawei/Documents/项目文档/WhatsLLM/research/NTL-R05B-DATA01/prompt_bank/`

| 文件名 | 含原文? | 进报告 ZIP? | 说明 | SHA-256 |
|---|:---:|:---:|---|---|
| `prompt_inventory.jsonl` | 是（隔离项 `null`） | **否（私有）** | 全量 3,638 条 Prompt 元数据与允许保留的逐字节原文 | `61c8e3a2e3827e64cf18a8a86410865c568f77dd3ccf93b1982cd837fd8b0316` |
| `claude_block_prompt_inventory.jsonl` | 是（隔离项 `null`） | **否（私有）** | `claude_5models` 子集（3,338 条，带状态，非默认发送队列） | `3ee6a87eb1f98756e7f22a900e993c046dcff9bc276d324016fd3e7b938481e2` |
| `future_collection_plan.jsonl` | 是（仅非隔离候选） | **否（私有）** | 3,489 条去重 `RECOVERED_VERBATIM` 待补候选（`PENDING_PROVIDER_AND_USER_AUTHORIZATION`） | `c3ef6974b0d1c15dba63e4d30886b78c3cf8de2364653b9332aaa4e8749ba37c` |
| `prompt_inventory_index.csv` | **否** | 是 | 无原文全量索引（ID、block、hash、覆盖与处置） | `51ab22b80becad1bfb7150acb386625844616fbc09b3befc52d3b536d886006d` |
| `prompt_missing_model_matrix.csv` | **否** | 是 | 3,638 × 18 规范标签覆盖矩阵（区分未生成与已隔离） | `d150f2006dc1993062cfdbab4df2ad6cbd9e41cc8a478ca72628120883d834ec` |
| `missing_prompts.csv` | **否** | 是 | 缺失/部分恢复记录表（实测 `0` 条缺失，仅表头） | `eb6c5940af60de052326adddfb42f71aa3536824b112619e306a30672e391cf9` |
| `duplicate_prompt_groups.csv` | **否** | 是 | 43 组跨 block 精确/规范化重复组映射（129 行 hash/ID 记录，无原文） | `967b7a41ed199ed1ec1a1b4778cf55674bcda0c0e40b0f41b1fdf95152526979` |
| `quarantine_prompt_index.csv` | **否** | 是 | 107 条隔离 Prompt 的 ID/hash 与 R03 隔离行计数（无原文） | `9779bfdd711970a72d50ba9a27d8d7c1198c91b66a236919ab968f94aaa41a20` |
| `prompt_bank_manifest.json` | **否** | 是 | 全量守恒、覆写/隔离统计、双次确定性校验与 9 文件哈希 | `8173a1b9082639c550023f5863a44af8d5f743b199f5fa3e57ad664da1c4b71a` |
| `README_PROMPT_BANK.md` | **否** | 是 | 来源、列定义、CC BY 4.0 与上游条款说明、暂缓采集原因 | `f325bcef4aea05c4cf0adca7ea77b6315b6546881aee7132243cb88ad691a269` |

---

## 4. 暂缓采集边界与 AnyRouter 隔离声明

- 本轮对 `ntl_18model_corpus` 回答坚持 **零入训**，对任意渠道（含 OpenRouter、官方 API 及 AnyRouter.top）执行 **零请求、零生成、零费用、零密钥配置、零第三方导出**。
- AnyRouter.top 的适用条款、真实路由、潜在附加 system prompt 及是否允许批量数据合成完全交由用户另行研究；未经明确合法授权，严禁发送调用或通过包装/伪装客户端绕过限制。
