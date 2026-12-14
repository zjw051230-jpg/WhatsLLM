# NTL-D400-S3｜历史凭证保全与六方核验报告（`A400_HISTORICAL_RECEIPT_S3_AUDIT.md`）

- **状态标记**：`LOCAL_RESEARCH_ONLY` · `NOT_SUBMISSION_CLEARED` · `NEW_PAID_SPEND_USD=0`
- **A400 完整题准入现状**：**`N_tech = 0 / 400`** · **`N_admit = 0 / 400`** · **`N_comp = 0 / 400`**（严格短答口径下的条件上限维持 **`320 / 326`** 题，保留短答为 **`346 / 352`** 题；格式转换与单方回执均不等于完整题准入）

---

## 1. 阿里云百炼 `qwen3.8-max`：40 批原始输出已抢先只读保全并通过严格核验

针对百炼任务结束 30 天后自动删除的时限风险，本轮在零新增费用、零新生成请求、不改日志开关前提下，使用已有本地批任务授权密钥通过只读 `GET /compatible-mode/v1/files/{output_file_id}/content` 完成全部 **40 批 A400 对应批次（`seq 1..40`，原完成时间 `2026-12-12T21:33:12Z .. 21:38:54Z`）** 原始输出 JSONL 的本地脱敏权限（`0600`）保全与 SHA-256 清单落盘。

经升级后的 `s1_receipt_audit.py`（`verify_bailian_batch_outputs`，支持原生 `response.body`、强制 `(batch_id, custom_id)` 联合键、强制输入单条 `user` 消息与模型一致、强制整数 `HTTP 200`、字面 `finish_reason == "stop"` 以及输入提示词与本地回答双 SHA-256 精确比对）端到端实测结果（[A400_BAILIAN_QWEN_S3_AUDIT.json](A400_BAILIAN_QWEN_S3_AUDIT.json)）并经全新只读 `Sol high` 节点独立复算一致：

| 核验项 | 实测结果 |
|---|---|
| 覆盖批次数 / 样本行 | **40 / 40 批**，**400 / 400 行**（零重复、零缺行、零错误文件） |
| 原生响应状态与版本 | `HTTP 200`: **400/400** · `response.body.model == "qwen3.8-max"`: **400/400** · 字面 `finish_reason == "stop"`: **400/400**（零截断） |
| 输入提示词与本地回答精确比对 | `prompt_mismatch_rows = 0`（400/400 精确匹配，均为单条 `user` 消息）· `response_text_mismatch_rows = 0`（400/400 精确匹配本地合并表与 Qwen 结果表） |
| 审计层级与证据摘要 | `provenance_tier = native_bailian_exact_batch` · `status = PASS` · `receipt_evidence_sha256 = 1d025a4aa8df7ee2b70a1ebce305430233e5e9e3b01efa0e37a7dd4fe7e5e276` |
| 准入边界声明 | `format_conversion_is_not_full_admission = true`（仅证明 Qwen 400 格，不构成 A400 完整题准入） |

---

## 2. OpenRouter（优先 397 条 `gemini-3.7-flash` 及 Google / OpenAI / Anthropic）

- **本地可回连数量**：**`0 / 397`**（`gemini-3.7-flash`）及 **`0`**（OpenRouter 其余 A400 格）。
- **只读接口核验结果**：使用本地已有 `openrouter.json` 尝试只读 `GET /api/v1/key` 与 `GET /api/v1/activity`，均返回 **`HTTP 401 (User not found.)`**（旧密钥已失效且 `/api/v1/activity` 需账号/管理级权限；未发送任何生成请求、未打印密钥）。
- **结构性映射核查结论（停止无效追查）**：
  1. `2026-12-11..12` 采集期间，本地 `openrouter_{google,openai,anthropic}_results.csv` 与 `data/anyrouter/log/` **未记录逐行 `generation_id`（`gen-...`）或逐行请求时间戳**；
  2. OpenRouter Activity Dashboard 导出的 CSV 仅含 `generation_id / created_at / model / provider_name / tokens / cost / finish_reason`，在 `data_collection="deny"` 策略下**不包含提示词或回答正文**；汇总 CSV 亦无法单独证明每篇本地文章的实际返回版本或建立无碰撞的 1-to-1 绑定；
  3. **最小账号导出范围（若用户仍需核查路由是否触发 3.7→3.8 转发）**：仅在 OpenRouter 控制台导出 `2026-12-11` 至 `2026-12-12` 对应项目的 Activity CSV（不发密钥、不改日志开关、不发新请求），用于只读排查 `google/gemini-3.7-flash` 的 `provider_name` 与 `model` 分布；**若该导出无法与本地 397 篇建立无歧义的逐行唯一绑定，则按规则确认 `gemini-3.7-flash` 可证数为 `0 / 397` 并停止无效追查**。

---

## 3. 其余供应商与全局准入阻塞汇总

| 类别 / 阻塞项 | A400 覆盖格数 | 本轮实测可证行级回执 | 现状说明 |
|---|---:|---:|---|
| **Aliyun Bailian (`qwen3.8-max`)** | 400 | **400 / 400（已保全并独立复算 PASS）** | 抢先落盘 40 批原始输出 JSONL，消除 30 天删档风险；G3 缺口净减 400 格 |
| **OpenRouter `gemini-3.7-flash`（G2）** | 397 | **0 / 397** | 本地无 `generation_id`，旧 key HTTP 401；需账号侧最小只读导出评估是否存在唯一绑定 |
| **OpenRouter 其余 Google/OpenAI/Anthropic（G3）** | 3,557 | **0 / 3,557** | 同上，本地仅存 `usage.csv` 汇总与错误日志，无逐行 `generation_id` |
| **Kimi (`kimi-k3`)** | 400 | **0 / 400** | A400 全部 400 条均产自首轮原生 Moonshot 阶段（源表 1–1,130 行，早于带 `request_id` 的 Modal/OpenRouter 阶段），本地无逐行服务端回执 ID |
| **GLM (`glm-5.3`, `glm-5.3-flash`)** | 800 | **0 / 800** | `data/anyrouter/log/glm/` 为空目录，无逐行服务端回执 |
| **G1 受控边界防重 & G4 原库 `O` 与六方权属** | 5,157 新格 + 原库 `O` | 待 Controller 核验 | 尚未签核 |

**结论**：S3 实测已将 Qwen 400/400 格从「待导出」推进至「已保全且双哈希精确可证」，但 A400 完整题可用数仍为 **`0 / 400`**，不阻塞 Route 2（`G/B/U/L`）与独立公共池 `P137` 准备。
